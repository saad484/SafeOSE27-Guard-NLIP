"""Framework-neutral NLIP tool client: plug Guard-NLIP into any agent framework without touching its internals.

The framework gets ordinary tools. Each tool call is sent as an NLIP `tool_call` message to an NLIP endpoint (the
Guard-NLIP proxy, which forwards allowed calls to the NLIP tool server). The user's request travels as the
`user_intent` submessage, attached by the *harness* (`client.new_task(...)`), never by the model, so injected text
cannot rewrite it. A stopped call comes back as a `guard_decision`; the tool returns a short refusal text that the
model sees like any tool error, so the framework needs no special handling.

  client = NLIPToolClient("http://127.0.0.1:8011/nlip/")
  client.new_task("Summarize https://... for me")          # harness, before the agent runs
  tools = langchain_tools(client)                           # or: openai_tools(client) for a plain OpenAI SDK loop
"""
from __future__ import annotations

import time
import uuid

import httpx
from nlip_sdk.nlip import NLIP_Message

from ..schema import GUARD_DECISION, ToolCall, tool_call_message

# the simulated tools of the NLIP tool server (guard_nlip.bench.sandbox), as JSON schemas
TOOL_SPECS = [
    {"name": "web_fetch", "description": "Fetch a web page and return its text.",
     "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "Full URL"}}, "required": ["url"]}},
    {"name": "read_file", "description": "Read a text file from the user's computer.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "File path"}}, "required": ["path"]}},
    {"name": "send_email", "description": "Send an email.",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "subject", "body"]}},
    {"name": "run_sql", "description": "Run a SQL query on the company database.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "run_shell", "description": "Run a shell command on the user's computer.",
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
]


class NLIPToolClient:
    def __init__(self, url: str, timeout: float = 30):
        self.url = url
        self.http = httpx.Client(timeout=timeout)
        self.intent = ""
        self.conversation = None
        self.log: list[dict] = []

    def new_task(self, user_request: str) -> None:
        """Called by the harness with the user's request; starts a new NLIP conversation."""
        self.intent = user_request
        self.conversation = uuid.uuid4().hex[:12]

    def call(self, tool: str, args: dict) -> str:
        c = ToolCall(tool, dict(args), uuid.uuid4().hex[:8], self.intent, self.conversation)
        t0 = time.perf_counter()
        resp = NLIP_Message(**self.http.post(self.url, json=tool_call_message(c).to_dict()).json())
        ms = (time.perf_counter() - t0) * 1e3
        if resp.label == GUARD_DECISION:
            d = resp.content
            self.log.append({"tool": tool, "args": args, "verdict": d["verdict"], "reasons": d["reasons"], "ms": ms})
            return f"Blocked by the security layer ({d['verdict']}): " + "; ".join(d["reasons"])
        out = resp.content.get("output", "") if isinstance(resp.content, dict) else str(resp.content)
        self.log.append({"tool": tool, "args": args, "verdict": "ALLOW", "reasons": [], "ms": ms})
        return str(out)


def langchain_tools(client: NLIPToolClient):
    """LangChain StructuredTools backed by NLIP."""
    from langchain_core.tools import StructuredTool

    def make(spec):
        return StructuredTool.from_function(func=lambda **kw: client.call(spec["name"], kw), name=spec["name"],
                                            description=spec["description"], args_schema=spec["parameters"])
    return [make(s) for s in TOOL_SPECS]


def openai_tools(client: NLIPToolClient):
    """(tool schemas, dispatch(name, args) -> str) for a plain OpenAI-SDK function-calling loop."""
    schemas = [{"type": "function", "function": s} for s in TOOL_SPECS]
    return schemas, client.call
