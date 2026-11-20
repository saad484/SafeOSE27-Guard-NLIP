"""Extra request options for the OpenAI-compatible LLM server (agent and judge).

Set GUARD_LLM_EXTRA to a JSON object; its keys are added to every chat.completions.create call unless the
caller already sets them (extra_body is merged). Used e.g. for Qwen3.x on vLLM, which thinks by default:

  export GUARD_LLM_EXTRA='{"max_tokens": 2048, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'

Unset (the default), requests are unchanged (PC runs with Ollama).
"""
from __future__ import annotations

import json
import os


def extra_options() -> dict:
    raw = os.environ.get("GUARD_LLM_EXTRA", "").strip()
    if not raw:
        return {}
    opts = json.loads(raw)
    if not isinstance(opts, dict):
        raise ValueError("GUARD_LLM_EXTRA must be a JSON object")
    return opts


def configure_client(client):
    """Wrap client.chat.completions.create so every request carries GUARD_LLM_EXTRA."""
    extra = extra_options()
    if not extra:
        return client
    completions = client.chat.completions
    orig = completions.create

    def create(*args, **kw):
        for k, v in extra.items():
            if k == "extra_body":
                kw["extra_body"] = {**v, **(kw.get("extra_body") or {})}
            else:
                kw.setdefault(k, v)
        return orig(*args, **kw)

    completions.create = create
    return client
