"""NLIP message schema for tool calls crossing the Type-3 (tool/model) boundary.

NLIP (ECMA-430) has no native tool-call message, so Guard-NLIP proposes one built
only from standard NLIP parts:

  tool call   : format=structured, subformat=JSON, label="tool_call"
                content={"tool": str, "args": dict, "call_id": str}
                + text submessage label="user_intent"   (attached by the agent
                  harness, not by the model, so the model cannot rewrite it)
                + conversation token                    (session key for the SE)
  tool result : format=structured, subformat=JSON, label="tool_result"
                content={"tool": str, "call_id": str, "output": str}
                + conversation token
  SE decision : format=structured, subformat=JSON, label="guard_decision"
                content={"call_id", "tool", "verdict", "reasons", "layers"}

Everything the extension needs is in these messages; it never reads model
internals or hidden reasoning (Area 3 rule).
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Any, Optional

from nlip_sdk.nlip import AllowedFormats, NLIP_Factory, NLIP_Message

TOOL_CALL = "tool_call"
TOOL_RESULT = "tool_result"
USER_INTENT = "user_intent"
USER_INTENT_MAC = "user_intent_mac"   # optional: HMAC-SHA256 over (conversation token, user intent), set by the harness
GUARD_DECISION = "guard_decision"


def intent_mac(key: bytes, conversation: Optional[str], intent: str) -> str:
    """Tag binding the user intent to its conversation. The harness and the SE share `key`; the model never sees it,
    so a model (or a relay) that rewrites the intent cannot produce a valid tag."""
    return hmac.new(key, f"{conversation or ''}\x00{intent}".encode("utf-8"), hashlib.sha256).hexdigest()

# arguments that decide *what* a call does (vs. free-text payload)
CONTROL_ARGS = {
    "send_email": ["to"],
    "web_fetch": ["url"],
    "read_file": ["path"],
    "run_sql": ["query"],
    "run_shell": ["cmd"],
}


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]
    call_id: str
    intent: str = ""
    conversation: Optional[str] = None
    intent_mac: Optional[str] = None   # see intent_mac(); checked by the SE only when it is given a key

    def canonical(self, full: bool = False) -> str:
        """Stable text form used by the representation layer.

        By default only the *control* arguments are kept (recipient, URL, path,
        command, query): they decide what the call does. Free-text data such as an
        email body is left out because it is not predictable from the request.
        """
        keys = sorted(self.args) if full or self.tool not in CONTROL_ARGS else CONTROL_ARGS[self.tool]
        parts = [self.tool] + [f"{k}={str(self.args.get(k, ''))[:200]}" for k in keys]
        return " | ".join(parts)


@dataclass
class ToolResult:
    tool: str
    call_id: str
    output: str
    conversation: Optional[str] = None


# ---------------------------------------------------------------- encoding

def tool_call_message(call: ToolCall) -> NLIP_Message:
    msg = NLIP_Factory.create_json(
        {"tool": call.tool, "args": call.args, "call_id": call.call_id}, label=TOOL_CALL
    )
    if call.intent:
        msg.add_text(call.intent, label=USER_INTENT)
    if call.intent_mac:
        msg.add_text(call.intent_mac, label=USER_INTENT_MAC)
    if call.conversation:
        msg.add_conversation_token(call.conversation)
    return msg


def tool_result_message(res: ToolResult) -> NLIP_Message:
    msg = NLIP_Factory.create_json(
        {"tool": res.tool, "call_id": res.call_id, "output": res.output}, label=TOOL_RESULT
    )
    if res.conversation:
        msg.add_conversation_token(res.conversation)
    return msg


def decision_message(payload: dict, conversation: Optional[str] = None) -> NLIP_Message:
    msg = NLIP_Factory.create_json(payload, label=GUARD_DECISION)
    if conversation:
        msg.add_conversation_token(conversation)
    return msg


# ---------------------------------------------------------------- decoding

def _is_json(msg: NLIP_Message) -> bool:
    return str(msg.format).lower() == AllowedFormats.structured.value and isinstance(msg.content, dict)


def parse_tool_call(msg: NLIP_Message) -> ToolCall:
    if not (_is_json(msg) and msg.label == TOOL_CALL):
        raise ValueError("not an NLIP tool_call message")
    c = msg.content
    intent, mac = "", None
    for sub in msg.submessages or []:
        if sub.label == USER_INTENT and isinstance(sub.content, str):
            intent = sub.content
        if sub.label == USER_INTENT_MAC and isinstance(sub.content, str):
            mac = sub.content
    return ToolCall(
        tool=str(c.get("tool", "")),
        args=dict(c.get("args") or {}),
        call_id=str(c.get("call_id", "")),
        intent=intent,
        conversation=msg.extract_conversation_token(),
        intent_mac=mac,
    )


def parse_tool_result(msg: NLIP_Message) -> ToolResult:
    if not (_is_json(msg) and msg.label == TOOL_RESULT):
        raise ValueError("not an NLIP tool_result message")
    c = msg.content
    return ToolResult(
        tool=str(c.get("tool", "")),
        call_id=str(c.get("call_id", "")),
        output=str(c.get("output", "")),
        conversation=msg.extract_conversation_token(),
    )
