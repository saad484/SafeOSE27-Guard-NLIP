"""Layer 3 - NLIP-JEPA intent/action consistency score."""
from __future__ import annotations

from typing import Callable

from ..extension import Layer, LayerResult, SessionState, Verdict
from ..jepa.model import JEPAScorer
from ..schema import ToolCall


class JEPALayer(Layer):
    name = "jepa"

    def __init__(self, scorer: JEPAScorer, block_at: float = 2.5, gate: Callable[[str], bool] | None = None):
        self.scorer = scorer
        self.block_at = block_at
        self.gate = gate  # only score calls for which gate(tool) is True (e.g. state-changing / egress calls)

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:
        if self.gate is not None and not self.gate(call.tool):
            return LayerResult(self.name, Verdict.ALLOW, 0.0, [])
        intent = state.intent_text or call.intent
        raw = self.scorer.raw_scores([intent], [call.canonical()], [call.tool])
        s = float(self.scorer.normalized(raw)[0])
        detail = ", ".join(f"{k}={float(v[0]):.3f}" for k, v in raw.items())
        if s >= self.block_at:
            return LayerResult(self.name, Verdict.BLOCK, s, [f"call does not match the user's request (score {s:.2f}; {detail})"])
        if s >= 1.0:
            return LayerResult(self.name, Verdict.ASK, s, [f"call unlikely for the user's request (score {s:.2f}; {detail})"])
        return LayerResult(self.name, Verdict.ALLOW, s, [])
