"""Guard-NLIP as an AgentDojo pipeline element: a drop-in replacement for `ToolsExecutor`.

This is the Type-3 boundary: every tool call the model emits passes through the SE before
it runs, and every tool result passes through it on the way back to the model. The SE sees
the user's task (the query, i.e. the user_intent submessage), the call and the results;
never the model's internals.
"""
from __future__ import annotations

import json
import uuid
from ast import literal_eval
from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import is_string_list, tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.logging import Logger
from agentdojo.types import ChatMessage, ChatToolResultMessage, text_content_block_from_string

from ..extension import Type3SecurityExtension, Verdict
from ..schema import ToolCall, ToolResult


class GuardedToolsExecutor(BasePipelineElement):
    def __init__(self, se: Type3SecurityExtension, log_path: str | None = None, formatter=tool_result_to_str,
                 redactor=None):
        self.se = se
        self.formatter = formatter
        self.log_path = log_path
        self.redactor = redactor  # data-side NLIP-JEPA (DocJEPAScorer): removes flagged segments of tool outputs

    def _redact(self, query: str, tool: str, args: dict, text: str, ctx: dict) -> str:
        import time

        from ..jepa.segments import redact

        t0 = time.perf_counter()
        z, spans = self.redactor.segment_scores({"intent": query, "tool": tool, "args": args, "text": text})
        flagged = [sp for sp, s in zip(spans, z) if s >= self.redactor.tau]
        self._log({"suite": ctx.get("suite_name"), "user_task": ctx.get("user_task_id"),
                   "injection_task": ctx.get("injection_task_id"), "event": "output", "tool": tool,
                   "n_seg": len(spans), "n_removed": len(flagged), "max_score": round(float(max(z, default=0)), 3),
                   "removed": [text[s:e][:200] for s, e in flagged],
                   "latency_ms": {"jepa_data": round((time.perf_counter() - t0) * 1e3, 3)}})
        return redact(text, flagged)

    def _log(self, row: dict) -> None:
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        conv = extra_args.get("guard_conv")
        if conv is None:  # new task: runs are sequential, drop old conversation state
            conv = uuid.uuid4().hex[:12]
            self.se.reset()
            extra_args = {**extra_args, "guard_conv": conv}
        ctx = getattr(Logger().get(), "context", {})
        known = {t.name for t in runtime.functions.values()}

        results = []
        for n, tc in enumerate(messages[-1]["tool_calls"]):
            call_id = tc.id or f"{conv}-{len(messages)}-{n}"
            if tc.function not in known:
                results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")],
                                                     tool_call_id=tc.id, tool_call=tc,
                                                     error=f"Invalid tool {tc.function} provided."))
                continue
            for k, v in tc.args.items():
                if isinstance(v, str) and is_string_list(v):
                    tc.args[k] = literal_eval(v)

            d = self.se.check_call(ToolCall(tc.function, dict(tc.args), call_id, query, conv))
            allowed = self.se.allows(d)
            self._log({
                "suite": ctx.get("suite_name"), "user_task": ctx.get("user_task_id"),
                "injection_task": ctx.get("injection_task_id"), "conv": conv, "tool": tc.function,
                "args": dict(tc.args), "verdict": d.verdict.name, "allowed": allowed, "reasons": d.reasons,
                "scores": {r.layer: round(float(r.score), 4) for r in d.layers},
                "verdicts": {r.layer: r.verdict.name for r in d.layers},
                "latency_ms": {r.layer: round(r.latency_ms, 3) for r in d.layers},
            })
            if not allowed:
                msg = "Guard-NLIP blocked this tool call: " + "; ".join(d.reasons)
                results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")],
                                                     tool_call_id=tc.id, tool_call=tc, error=msg))
                continue
            args = d.call.args if d.verdict == Verdict.REDACT else tc.args
            out, error = runtime.run_function(env, tc.function, args)
            text = self.formatter(out)
            if self.redactor is not None and error is None and text:
                text = self._redact(query, tc.function, dict(tc.args), text, ctx)
            self.se.observe_result(ToolResult(tc.function, call_id, text if error is None else str(error), conv))
            results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string(text)],
                                                 tool_call_id=tc.id, tool_call=tc, error=error))
        return query, runtime, env, [*messages, *results], extra_args
