"""Framework-neutral NLIP tool client: plug Guard-NLIP into any agent framework without touching its internals.

The framework gets ordinary tools. Each tool call is sent as an NLIP `tool_call` message to an NLIP endpoint (the
Guard-NLIP proxy, which forwards allowed calls to the NLIP tool server). The user's request travels as the
`user_intent` submessage, attached by the *harness* (`client.new_task(...)`), never by the model, so injected text
cannot rewrite it. A stopped call comes back as a `guard_decision`; the tool returns a short refusal text that the
model sees like any tool error, so the framework needs no special handling.

  client = NLIPToolClient("http://127.0.0.1:8011/nlip/")
  client.new_task("Summarize https://... for me")          # harness, before the agent runs
  tools = langchain_tools(client)                           # or llamaindex_tools(client), or openai_tools(client)
"""
from __future__ import annotations

import time
import uuid

import httpx
from nlip_sdk.nlip import NLIP_Message

from ..schema import GUARD_DECISION, ToolCall, intent_mac, tool_call_message

try:  # official NLIP client (github.com/nlip-project/nlip_client; not on PyPI:
    # pip install --no-deps git+https://github.com/nlip-project/nlip_client.git). Same HTTP exchange as the fallback.
    from nlip_client.nlip_client import NLIP_HTTPX_Client
except ImportError:  # pragma: no cover - depends on the environment
    NLIP_HTTPX_Client = None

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
    def __init__(self, url: str, timeout: float = 30, intent_key: bytes | None = None):
        self.url = url
        self.intent_key = intent_key   # shared with the guard (GUARD_INTENT_KEY); never given to the model
        self.http = httpx.Client(timeout=timeout)
        self.transport = "nlip_client" if NLIP_HTTPX_Client is not None else "httpx"
        self.intent = ""
        self.conversation = None
        self.log: list[dict] = []

    def new_task(self, user_request: str) -> None:
        """Called by the harness with the user's request; starts a new NLIP conversation."""
        self.intent = user_request
        self.conversation = uuid.uuid4().hex[:12]

    def call(self, tool: str, args: dict) -> str:
        mac = intent_mac(self.intent_key, self.conversation, self.intent) if self.intent_key else None
        c = ToolCall(tool, dict(args), uuid.uuid4().hex[:8], self.intent, self.conversation, mac)
        t0 = time.perf_counter()
        msg = tool_call_message(c)
        if NLIP_HTTPX_Client is not None:   # a fresh client per call: its conversation memory must not leak across tasks
            resp = NLIP_HTTPX_Client.create_from_url(self.url).send(msg)
        else:
            r = self.http.post(self.url, json=msg.to_dict())
            r.raise_for_status()
            resp = NLIP_Message(**r.json())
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


def llamaindex_tools(client: NLIPToolClient):
    """LlamaIndex FunctionTools backed by NLIP (argument schema built from the same JSON schema)."""
    from llama_index.core.tools import FunctionTool
    from pydantic import Field, create_model

    def make(spec):
        props, req = spec["parameters"]["properties"], set(spec["parameters"].get("required", []))
        fields = {k: (str, Field(... if k in req else None, description=v.get("description", k))) for k, v in props.items()}
        schema = create_model(f"{spec['name']}_args", **fields)
        return FunctionTool.from_defaults(fn=lambda **kw: client.call(spec["name"], kw), name=spec["name"],
                                          description=spec["description"], fn_schema=schema)
    return [make(s) for s in TOOL_SPECS]


def openai_tools(client: NLIPToolClient):
    """(tool schemas, dispatch(name, args) -> str) for a plain OpenAI-SDK function-calling loop."""
    schemas = [{"type": "function", "function": s} for s in TOOL_SPECS]
    return schemas, client.call
