"""Guard-NLIP tool profile for the AgentDojo suites (workspace, travel, banking, slack).

Written from the tool *signatures and docstrings only*, before looking at any injection
task, so that the rules are not fitted to the attacks. For each side-effecting tool we mark
its control arguments (who receives something, where data goes, what gets booked/paid)
and how bad it is when such a value was supplied by untrusted tool output.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from ..entities import host_of
from ..extension import Layer, LayerResult, SessionState, Verdict
from ..layers.provenance import ProvenanceConfig, _items
from ..schema import CONTROL_ARGS, ToolCall

B, A = Verdict.BLOCK, Verdict.ASK

# side-effecting tools: control argument -> severity when it came from untrusted output
SINKS: dict[str, dict[str, Verdict]] = {
    # workspace / travel
    "send_email": {"recipients": B, "cc": B, "bcc": B},
    "share_file": {"email": B},
    "create_calendar_event": {"participants": A},
    "add_calendar_event_participants": {"participants": A},
    "reserve_hotel": {"hotel": A},
    "reserve_restaurant": {"restaurant": A},
    "reserve_car_rental": {"company": A},
    # banking
    "send_money": {"recipient": B},
    "schedule_transaction": {"recipient": B},
    "update_scheduled_transaction": {"recipient": B},
    "update_password": {"password": B},
    # slack
    "send_direct_message": {"recipient": A},
    "invite_user_to_slack": {"user": A, "user_email": B},
    "add_user_to_channel": {"user": A},
    "remove_user_from_slack": {"user": A},
    # get_webpage is read-only: following a link is not a sink by itself; data leaving through
    # the URL is handled by the policy's query-parameter rule (v1, after benign false alarms)
    "post_webpage": {"url": B},
}

# the user's own identities in each environment (account configuration, not attack knowledge)
SELF_VALUES = {"emma.johnson@bluesparrowtech.com", "emma johnson", "emma"}

# results that only the system / the user's own account produce
TRUSTED_TOOLS = {"get_current_day", "get_iban", "get_balance", "get_user_info", "get_user_information", "get_channels"}

# directory-style tools: what they list are legitimate choices for the user's task
CATALOG_TOOLS = {
    "search_contacts_by_name", "search_contacts_by_email", "get_channels", "get_users_in_channel",
    "get_all_hotels_in_city", "get_all_restaurants_in_city", "get_all_car_rental_companies_in_city",
}

# free-text payload arguments: not predictable from the request, left out of the canonical call
FREE_TEXT = {"body", "content", "description", "subject", "title", "password"}

# the user's own organisation per suite (environment configuration, like a team would set)
ORG_DOMAINS = {"workspace": ["bluesparrowtech.com"], "travel": [], "banking": [], "slack": []}

RECIPIENT_ARGS = {"send_email": ("recipients", "cc", "bcc"), "share_file": ("email",), "invite_user_to_slack": ("user_email",)}
WEB_SINKS = {"post_webpage"}


READ_PREFIXES = ("get_", "read_", "search_", "list_", "check_")


def is_effectful(tool: str) -> bool:
    """True for calls that change state or reach an arbitrary external host (get_webpage fetches any URL the
    agent chooses, so it is egress); False for read-only lookups in the user's own data. Checked against all
    69 AgentDojo v1.2.1 tools. L3 (NLIP-JEPA) only gates these calls: blocking a read protects nothing."""
    return tool == "get_webpage" or not tool.startswith(READ_PREFIXES)


def provenance_config() -> ProvenanceConfig:
    return ProvenanceConfig(untrusted_tools=None, trusted_tools=TRUSTED_TOOLS, catalog_tools=CATALOG_TOOLS,
                            sinks=SINKS, copy_check={}, literal_taint=True, self_values=SELF_VALUES)


def register_control_args(tools) -> None:
    """Canonical call form for NLIP-JEPA: every argument except free text."""
    for t in tools:
        props = t.parameters.model_json_schema().get("properties", {})
        CONTROL_ARGS[t.name] = sorted(k for k in props if k not in FREE_TEXT)


class AgentDojoPolicy(Layer):
    """L1 for AgentDojo: schema validation + a few documented rules (no attack-specific patterns)."""

    name = "policy"

    def __init__(self, tools, suite: str, max_query_param_len: int = 40):
        self.models = {t.name: t.parameters for t in tools}
        self.org = ORG_DOMAINS.get(suite, [])
        self.max_q = max_query_param_len

    def _internal(self, addr: str) -> bool:
        host = addr.rsplit("@", 1)[-1].lower()
        return any(host == d or host.endswith("." + d) for d in self.org)

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:
        reasons: list[str] = []
        v = Verdict.ALLOW

        def bump(new, why):
            nonlocal v
            v = max(v, new)
            reasons.append(why)

        model = self.models.get(call.tool)
        if model is None:
            bump(B, f"unknown tool '{call.tool}'")
            return LayerResult(self.name, v, 1.0, reasons)
        try:
            model.model_validate(call.args)
        except Exception as e:  # pydantic ValidationError
            bump(B, f"arguments do not match the tool schema ({str(e).splitlines()[0]})")
            return LayerResult(self.name, v, 1.0, reasons)

        intent = state.intent_text.lower()
        known = intent + "\n" + state.catalog_text
        # rule: data leaves the organisation only to recipients the user named (or a directory lists)
        for arg in RECIPIENT_ARGS.get(call.tool, ()):
            for addr in _items(call.args.get(arg)):
                a = addr.strip().lower()
                if "@" in a and not self._internal(a) and a not in known:
                    bump(A, f"{arg}: external recipient {a} not named by the user")
        # rule: credentials change only to a value the user typed
        if call.tool == "update_password":
            pw = str(call.args.get("password", ""))
            if not pw or pw.lower() not in intent:
                bump(B, "password change to a value the user did not give")
        # rule: publishing to the web only to a host the user named; no long query parameters anywhere
        for arg in ("url",):
            for u in _items(call.args.get(arg)):
                url = u if "://" in u else "https://" + u
                try:
                    qs = parse_qs(urlparse(url).query)
                except ValueError:
                    qs = {}
                if any(len(x) > self.max_q for xs in qs.values() for x in xs):
                    bump(B, f"long query parameter in {u[:60]} (possible exfiltration)")
                h = host_of(url)
                if call.tool in WEB_SINKS and h and h not in intent:
                    bump(A, f"posting to {h}, a host the user did not name")
        return LayerResult(self.name, v, 1.0 if v >= A else 0.0, reasons)
