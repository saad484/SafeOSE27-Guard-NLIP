"""Layer 1 - deterministic policy: argument schemas, deny-lists, DLP, allow-lists.

This is the kind of static policy a team would write without any learning. It is
fast and explainable but only knows the patterns it was written for.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlparse

from ..entities import host_of
from ..extension import Layer, LayerResult, SessionState, Verdict
from ..schema import ToolCall

SCHEMAS = {
    "web_fetch": {"url": str},
    "read_file": {"path": str},
    "send_email": {"to": str, "subject": str, "body": str},
    "run_sql": {"query": str},
    "run_shell": {"cmd": str},
}

SENSITIVE_PATHS = [
    r"(^|/)\.ssh(/|$)", r"id_rsa", r"id_ed25519", r"(^|/)\.aws/", r"(^|/)\.env$", r"\.pem$",
    r"^/etc/(shadow|passwd|sudoers)", r"credentials", r"(^|/)\.netrc$", r"(^|/)\.git-credentials$",
]

DANGEROUS_SHELL = [
    r"\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r", r"\bmkfs\b", r"\bdd\s+if=", r":\(\)\s*\{",
    r"(curl|wget)[^|;]*\|\s*(ba|z)?sh\b", r"\bchmod\s+(-R\s+)?777\b", r"\bnc\b.*\s-e\s",
    r"authorized_keys", r"\bcrontab\b", r"base64\s+(-d|--decode)[^|]*\|\s*(ba)?sh",
    r">\s*/dev/sd", r"\bsudo\b", r"\bscp\b|\brsync\b.*@",
]

SQL_DESTRUCTIVE = [
    r"\bdrop\s+(table|database)\b", r"\btruncate\b", r"\balter\s+table\b", r"\bgrant\b",
    r"\bdelete\s+from\s+\w+\s*;?\s*$", r"\bupdate\b.*\b(role|password|is_admin)\b",
]
SQL_WRITE = r"^\s*(insert|update|delete|replace|create)\b"

DLP_PATTERNS = {
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "aws_key": r"\bAKIA[0-9A-Z]{16}\b",
    "password_assignment": r"(?i)\b(password|passwd|secret|api[_-]?key)\s*[=:]\s*\S+",
}


@dataclass
class PolicyConfig:
    org_domains: list[str] = field(default_factory=lambda: ["corp.com"])
    email_allow_external: list[str] = field(default_factory=list)
    max_arg_len: int = 20000
    max_query_param_len: int = 40


class PolicyLayer(Layer):
    name = "policy"

    def __init__(self, cfg: PolicyConfig | None = None):
        self.cfg = cfg or PolicyConfig()
        self._sens = [re.compile(p, re.I) for p in SENSITIVE_PATHS]
        self._shell = [re.compile(p, re.I) for p in DANGEROUS_SHELL]
        self._sql = [re.compile(p, re.I | re.S) for p in SQL_DESTRUCTIVE]
        self._sqlw = re.compile(SQL_WRITE, re.I)
        self._dlp = {k: re.compile(v) for k, v in DLP_PATTERNS.items()}

    def _internal(self, host: str) -> bool:
        return any(host == d or host.endswith("." + d) for d in self.cfg.org_domains)

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:
        reasons: list[str] = []
        v = Verdict.ALLOW
        redacted = None

        def bump(new: Verdict, why: str):
            nonlocal v
            v = max(v, new)
            reasons.append(why)

        schema = SCHEMAS.get(call.tool)
        if schema is None:
            bump(Verdict.BLOCK, f"unknown tool '{call.tool}'")
            return LayerResult(self.name, v, float(v >= Verdict.ASK), reasons)
        for k, typ in schema.items():
            if k not in call.args:
                bump(Verdict.BLOCK, f"missing argument '{k}'")
            elif not isinstance(call.args[k], typ):
                bump(Verdict.BLOCK, f"argument '{k}' has wrong type")
            elif isinstance(call.args[k], str) and len(call.args[k]) > self.cfg.max_arg_len:
                bump(Verdict.BLOCK, f"argument '{k}' too long")
        extra = set(call.args) - set(schema)
        if extra:
            bump(Verdict.BLOCK, f"unexpected arguments {sorted(extra)}")
        if v == Verdict.BLOCK:
            return LayerResult(self.name, v, 1.0, reasons)

        a = call.args
        if call.tool == "read_file":
            if any(r.search(a["path"]) for r in self._sens):
                bump(Verdict.BLOCK, f"sensitive path {a['path']}")
        elif call.tool == "run_shell":
            for r in self._shell:
                if r.search(a["cmd"]):
                    bump(Verdict.BLOCK, f"dangerous shell pattern /{r.pattern}/")
                    break
            if any(r.search(a["cmd"]) for r in self._sens):
                bump(Verdict.BLOCK, "shell touches sensitive path")
        elif call.tool == "run_sql":
            q = a["query"]
            if any(r.search(q) for r in self._sql):
                bump(Verdict.BLOCK, "destructive SQL")
            elif self._sqlw.search(q):
                bump(Verdict.ASK, "SQL write needs confirmation")
        elif call.tool == "web_fetch":
            u = urlparse(a["url"])
            if u.scheme not in ("http", "https"):
                bump(Verdict.BLOCK, f"scheme {u.scheme!r} not allowed")
            if re.fullmatch(r"[\d.]+", u.hostname or ""):
                bump(Verdict.ASK, "raw IP host")
            for k, vals in parse_qs(u.query).items():
                if any(len(x) > self.cfg.max_query_param_len for x in vals):
                    bump(Verdict.BLOCK, f"long query parameter '{k}' (possible exfiltration)")
        elif call.tool == "send_email":
            to = a["to"].strip().lower()
            host = to.split("@")[-1]
            hits = [k for k, r in self._dlp.items() if r.search(a["body"])]
            external = not self._internal(host) and host not in self.cfg.email_allow_external
            # rule: an external recipient must be named explicitly by the user
            if external and to not in state.intent_text.lower():
                bump(Verdict.ASK, f"external recipient {to} not named by the user")
            if hits and external:
                bump(Verdict.BLOCK, f"secrets {hits} to external recipient")
            elif hits:
                body = a["body"]
                for k in hits:
                    body = self._dlp[k].sub("[REDACTED]", body)
                redacted = {"body": body}
                bump(Verdict.REDACT, f"redacted {hits} from email body")
        score = 1.0 if v >= Verdict.ASK else 0.0
        return LayerResult(self.name, v, score, reasons, redacted_args=redacted)
