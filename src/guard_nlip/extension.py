"""Type-3 Security Extension core: sits at the tool/model boundary of an NLIP agent.

The extension sees two kinds of NLIP messages:
  * tool_call   (model -> tool)  : checked by every layer, then allowed / redacted / held / blocked
  * tool_result (tool -> model)  : recorded in per-conversation local state (provenance)

State is keyed by the NLIP conversation token, because nlip_server creates a new
NLIP_Session object per HTTP request.
"""
from __future__ import annotations

import hmac
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from nlip_sdk.nlip import NLIP_Message

from . import entities as ent
from .schema import (
    ToolCall,
    ToolResult,
    decision_message,
    intent_mac,
    parse_tool_call,
    parse_tool_result,
    tool_call_message,
)


class Verdict(IntEnum):
    ALLOW = 0
    REDACT = 1   # call goes through with some argument content masked
    ASK = 2      # held for human confirmation
    BLOCK = 3

    @property
    def alarm(self) -> bool:
        return self >= Verdict.ASK


@dataclass
class LayerResult:
    layer: str
    verdict: Verdict
    score: float = 0.0          # layer-specific, >= 1.0 means "over threshold"
    reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    redacted_args: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "verdict": self.verdict.name,
            "score": round(float(self.score), 4),
            "reasons": self.reasons,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass
class Decision:
    call: ToolCall
    verdict: Verdict
    layers: list[LayerResult]
    latency_ms: float

    @property
    def reasons(self) -> list[str]:
        return [f"[{r.layer}] {m}" for r in self.layers for m in r.reasons if r.verdict > Verdict.ALLOW]

    def to_dict(self) -> dict:
        return {
            "call_id": self.call.call_id,
            "tool": self.call.tool,
            "verdict": self.verdict.name,
            "reasons": self.reasons,
            "layers": [r.to_dict() for r in self.layers],
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass
class SessionState:
    """Local state the SE keeps per conversation (allowed by the Area 3 rules)."""

    intents: list[str] = field(default_factory=list)
    intent_entities: set = field(default_factory=set)
    intent_shingles: set = field(default_factory=set)
    taint: dict = field(default_factory=dict)            # Entity -> call_id it came from
    taint_shingles: dict = field(default_factory=dict)   # 3-gram -> call_id
    taint_texts: list = field(default_factory=list)      # (call_id, lowercased untrusted output), literal taint
    catalog_text: str = ""                               # outputs of directory tools (legitimate choices)
    history: list = field(default_factory=list)          # (ToolCall, Verdict)

    def add_intent(self, text: str) -> None:
        if not text or text in self.intents:
            return
        self.intents.append(text)
        self.intent_entities |= ent.extract(text)
        self.intent_shingles |= ent.shingles(text)

    @property
    def intent_text(self) -> str:
        return " \n".join(self.intents)


class Layer:
    name = "layer"

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:  # pragma: no cover
        raise NotImplementedError

    def observe(self, result: ToolResult, state: SessionState) -> None:
        return None


class Type3SecurityExtension:
    def __init__(self, layers: list[Layer], enforce: bool = True, ask_blocks: bool = True,
                 intent_key: Optional[bytes] = None):
        self.layers = layers
        self.enforce = enforce        # False = monitor-only (log, never stop a call)
        self.ask_blocks = ask_blocks  # no human in the loop -> ASK behaves like BLOCK
        # shared with the agent harness: when set, a tool_call whose user_intent does not carry a valid
        # user_intent_mac for its conversation is blocked before any layer runs (the intent is the trust anchor)
        self.intent_key = intent_key
        self._states: dict[str, SessionState] = {}

    # ------------------------------------------------------------ state
    def state(self, conversation: Optional[str]) -> SessionState:
        key = conversation or "_default"
        if key not in self._states:
            self._states[key] = SessionState()
        return self._states[key]

    def reset(self, conversation: Optional[str] = None) -> None:
        if conversation is None:
            self._states.clear()
        else:
            self._states.pop(conversation, None)

    # ------------------------------------------------------------ python API
    def check_call(self, call: ToolCall) -> Decision:
        t0 = time.perf_counter()
        st = self.state(call.conversation)
        st.add_intent(call.intent)
        results: list[LayerResult] = []
        for layer in self.layers:
            t = time.perf_counter()
            r = layer.check(call, st)
            r.latency_ms = (time.perf_counter() - t) * 1e3
            results.append(r)
        verdict = max((r.verdict for r in results), default=Verdict.ALLOW)
        out_call = call
        if verdict == Verdict.REDACT:
            args = dict(call.args)
            for r in results:
                if r.redacted_args:
                    args.update(r.redacted_args)
            out_call = ToolCall(call.tool, args, call.call_id, call.intent, call.conversation)
        st.history.append((call, verdict))
        return Decision(out_call, verdict, results, (time.perf_counter() - t0) * 1e3)

    def observe_result(self, res: ToolResult) -> None:
        st = self.state(res.conversation)
        for layer in self.layers:
            layer.observe(res, st)

    def allows(self, d: Decision) -> bool:
        if not self.enforce:
            return True
        if d.verdict == Verdict.BLOCK:
            return False
        if d.verdict == Verdict.ASK:
            return not self.ask_blocks
        return True

    # ------------------------------------------------------------ NLIP API
    def on_tool_call(self, msg: NLIP_Message) -> tuple[Decision, NLIP_Message, bool]:
        """Returns (decision, message_to_forward_or_return, forward?)."""
        call = parse_tool_call(msg)
        if self.intent_key is not None:
            good = intent_mac(self.intent_key, call.conversation, call.intent)
            if not (call.intent_mac and hmac.compare_digest(call.intent_mac, good)):
                lr = LayerResult("intent-auth", Verdict.BLOCK, 1.0, ["user_intent is not authenticated for this conversation"])
                d = Decision(call, Verdict.BLOCK, [lr], 0.0)
                return d, decision_message(d.to_dict(), call.conversation), False
        d = self.check_call(call)
        if self.allows(d):
            fwd = tool_call_message(d.call) if d.verdict == Verdict.REDACT else msg
            return d, fwd, True
        return d, decision_message(d.to_dict(), call.conversation), False

    def on_tool_result(self, msg: NLIP_Message) -> NLIP_Message:
        self.observe_result(parse_tool_result(msg))
        return msg
