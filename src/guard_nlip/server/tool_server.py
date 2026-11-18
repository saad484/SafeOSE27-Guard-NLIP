"""NLIP tool server: receives NLIP tool_call messages and runs them in the sandbox.

  uvicorn guard_nlip.server.tool_server:app --port 8010
"""
from __future__ import annotations

from nlip_sdk.nlip import NLIP_Factory, NLIP_Message
from nlip_server.server import NLIP_Session, SafeApplication, setup_server

from ..bench.sandbox import Sandbox
from ..schema import ToolResult, parse_tool_call, tool_result_message


class ToolSession(NLIP_Session):
    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox

    def execute(self, msg: NLIP_Message) -> NLIP_Message:
        try:
            call = parse_tool_call(msg)
        except ValueError as e:
            return NLIP_Factory.create_text(f"error: {e}")
        out = self.sandbox.execute(call.tool, call.args)
        return tool_result_message(ToolResult(call.tool, call.call_id, out, call.conversation))


class ToolApplication(SafeApplication):
    def __init__(self, sandbox: Sandbox | None = None):
        self.sandbox = sandbox or Sandbox()

    def create_session(self) -> NLIP_Session:
        return ToolSession(self.sandbox)


def make_app(sandbox: Sandbox | None = None):
    return setup_server(ToolApplication(sandbox))


app = make_app()
