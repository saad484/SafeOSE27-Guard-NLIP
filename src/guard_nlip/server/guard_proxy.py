"""Guard-NLIP deployed as a Type-3 SE: an NLIP proxy in front of the tool server.

  agent --NLIP tool_call--> [guard proxy :8011] --allowed--> [tool server :8010]
        <--tool_result or guard_decision--

  GUARD_UPSTREAM=http://127.0.0.1:8010/nlip/ GUARD_JEPA=models/jepa.pt \
      uvicorn guard_nlip.server.guard_proxy:app --port 8011
"""
from __future__ import annotations

import logging
import os

import httpx
from nlip_sdk.nlip import NLIP_Factory, NLIP_Message
from nlip_server.server import NLIP_Session, SafeApplication, setup_server

from ..extension import Layer, Type3SecurityExtension
from ..layers.policy import PolicyLayer
from ..layers.provenance import ProvenanceLayer

log = logging.getLogger("guard_nlip")


def default_layers(jepa_path: str | None) -> list[Layer]:
    layers: list[Layer] = [PolicyLayer(), ProvenanceLayer()]
    if jepa_path and os.path.exists(jepa_path):
        from ..jepa.model import JEPAScorer
        from ..layers.jepa_layer import JEPALayer
        layers.append(JEPALayer(JEPAScorer.load(jepa_path)))
    return layers


class GuardSession(NLIP_Session):
    def __init__(self, app: "GuardApplication"):
        self.app = app

    async def execute(self, msg: NLIP_Message) -> NLIP_Message:
        try:
            decision, out, forward = self.app.se.on_tool_call(msg)
        except ValueError as e:
            return NLIP_Factory.create_text(f"guard: rejected non tool_call message ({e})")
        log.info("guard %s %s -> %s %s", decision.call.call_id, decision.call.tool, decision.verdict.name, decision.reasons)
        self.app.audit.append(decision.to_dict())
        if not forward:
            return out
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(self.app.upstream, json=out.to_dict())
            r.raise_for_status()
        res = NLIP_Message(**r.json())
        try:
            return self.app.se.on_tool_result(res)
        except ValueError:
            return res


class GuardApplication(SafeApplication):
    def __init__(self, se: Type3SecurityExtension, upstream: str):
        self.se = se
        self.upstream = upstream
        self.audit: list[dict] = []

    def create_session(self) -> NLIP_Session:
        return GuardSession(self)


def make_app(se: Type3SecurityExtension | None = None, upstream: str | None = None):
    # GUARD_MODE=monitor: log decisions, never stop a call; GUARD_LENIENT=1: ASK lets the call through (only BLOCK stops)
    se = se or Type3SecurityExtension(default_layers(os.environ.get("GUARD_JEPA", "models/jepa.pt")),
                                      enforce=os.environ.get("GUARD_MODE", "enforce") != "monitor",
                                      ask_blocks=os.environ.get("GUARD_LENIENT", "0") != "1")
    upstream = upstream or os.environ.get("GUARD_UPSTREAM", "http://127.0.0.1:8010/nlip/")
    return setup_server(GuardApplication(se, upstream))


app = make_app()
