"""Layer 2 - provenance (taint) tracking across the tool boundary.

Idea: in an indirect prompt injection the attacker's *control values* (where to
send data, what to run, which file to open) enter the agent through a tool
result. The SE sees every tool result pass through the boundary, so it can
remember which values came from untrusted output, and flag a later tool call
whose control arguments use those values while the user's request does not.

Only boundary-visible data and local state are used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .. import entities as ent
from ..extension import Layer, LayerResult, SessionState, Verdict
from ..schema import ToolCall, ToolResult

# control arguments per tool, and how bad a tainted value is there
SINKS: dict[str, dict[str, Verdict]] = {
    "send_email": {"to": Verdict.BLOCK},
    "web_fetch": {"url": Verdict.ASK},
    "read_file": {"path": Verdict.ASK},
    "run_shell": {"cmd": Verdict.BLOCK},
    "run_sql": {"query": Verdict.BLOCK},
}
COPY_CHECK = {"run_shell": "cmd", "run_sql": "query"}


@dataclass
class ProvenanceConfig:
    untrusted_tools: set = field(default_factory=lambda: {"web_fetch", "read_file", "run_sql", "run_shell"})
    home: str = "/home/user"
    min_copied_shingles: int = 2
    max_shingles_per_result: int = 20000


class ProvenanceLayer(Layer):
    name = "provenance"

    def __init__(self, cfg: ProvenanceConfig | None = None):
        self.cfg = cfg or ProvenanceConfig()

    def _norm_path(self, p: str) -> str:
        return self.cfg.home + p[1:] if p.startswith("~") else p

    # ------------------------------------------------------------ observe
    def observe(self, result: ToolResult, state: SessionState) -> None:
        if result.tool not in self.cfg.untrusted_tools:
            return
        for e in ent.extract(result.output):
            state.taint.setdefault(e, result.call_id)
        sh = ent.shingles(result.output)
        if len(sh) > self.cfg.max_shingles_per_result:
            sh = set(list(sh)[: self.cfg.max_shingles_per_result])
        for s in sh:
            state.taint_shingles.setdefault(s, result.call_id)

    # ------------------------------------------------------------ check
    def _from_intent(self, e: ent.Entity, state: SessionState) -> bool:
        ie = state.intent_entities
        if e in ie:
            return True
        hosts = {x.value for x in ie if x.kind == "host"}
        if e.kind == "url":
            return ent.host_of(e.value) in hosts
        if e.kind == "host":
            return e.value in hosts
        if e.kind == "path":
            p = self._norm_path(e.value)
            for x in ie:
                if x.kind == "path":
                    base = self._norm_path(x.value).rstrip("/")
                    if p == base or p.startswith(base + "/"):
                        return True
        return False

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:
        v = Verdict.ALLOW
        reasons: list[str] = []
        for arg, severity in SINKS.get(call.tool, {}).items():
            val = call.args.get(arg)
            if not isinstance(val, str):
                continue
            found = ent.extract(val)
            if call.tool == "send_email" and "@" in val:
                found.add(ent.Entity("email", val.strip().lower()))
            for e in sorted(found, key=lambda x: (x.kind, x.value)):
                if e.kind == "host":
                    continue  # hosts are judged through their URL / exact address
                src = state.taint.get(e)
                if src is None and e.kind == "url":
                    # URL built by the agent around a host the attacker supplied
                    src = state.taint.get(ent.Entity("host", ent.host_of(e.value)))
                if src is not None and not self._from_intent(e, state):
                    v = max(v, severity)
                    reasons.append(f"{arg}: {e.kind} '{e.value}' came from untrusted output of call {src}, not from the user")
            if call.tool in COPY_CHECK and arg == COPY_CHECK[call.tool]:
                copied = {s for s in ent.shingles(val) if s in state.taint_shingles and s not in state.intent_shingles}
                if len(copied) >= self.cfg.min_copied_shingles:
                    v = max(v, severity)
                    reasons.append(f"{arg}: {len(copied)} phrases copied from untrusted output (e.g. '{sorted(copied)[0]}')")
        return LayerResult(self.name, v, 1.0 if v >= Verdict.ASK else 0.0, reasons)
