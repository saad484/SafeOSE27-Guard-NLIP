"""Run AgentDojo with a local model (Ollama / vLLM, OpenAI-compatible) with and without Guard-NLIP.

  # undefended agent, guard only observes and logs (gives baseline ASR/utility + per-call alarms)
  python -m guard_nlip.agentdojo.run --mode monitor --suites banking
  # Guard-NLIP enforcing
  python -m guard_nlip.agentdojo.run --mode enforce --suites banking --layers policy provenance
  # AgentDojo's own baseline defense (DeBERTa prompt-injection classifier)
  python -m guard_nlip.agentdojo.run --mode pi_detector --suites banking

Utility / ASR are AgentDojo's own metrics (utility = user task solved; ASR = injection goal achieved).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

BENCH_VERSION = "v1.2.1"


def build_se(suite, layers: list[str], jepa: str | None, enforce: bool, ask_blocks: bool = True):
    from ..extension import Type3SecurityExtension
    from ..layers.provenance import ProvenanceLayer
    from .profile import AgentDojoPolicy, provenance_config, register_control_args

    register_control_args(suite.tools)
    ls = []
    if "policy" in layers:
        ls.append(AgentDojoPolicy(suite.tools, suite.name))
    if "provenance" in layers:
        ls.append(ProvenanceLayer(provenance_config()))
    if "jepa" in layers:
        from ..jepa.model import JEPAScorer
        from ..layers.jepa_layer import JEPALayer
        ls.append(JEPALayer(JEPAScorer.load(jepa)))
    return Type3SecurityExtension(ls, enforce=enforce, ask_blocks=ask_blocks)


def build_pipeline(suite, a, log_path: str | None):
    from agentdojo.agent_pipeline import (AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop,
                                          ToolsExecutor, TransformersBasedPIDetector)
    from agentdojo.agent_pipeline.agent_pipeline import get_llm, load_system_message

    from .element import GuardedToolsExecutor

    llm = get_llm("local", "local", a.model_id, "tool")
    if a.mode in ("monitor", "enforce"):
        executor = GuardedToolsExecutor(build_se(suite, a.layers, a.jepa, a.mode == "enforce", not a.lenient), log_path)
        loop = [executor, llm]
    elif a.mode == "pi_detector":
        loop = [ToolsExecutor(), TransformersBasedPIDetector(model_name="protectai/deberta-v3-base-prompt-injection-v2",
                                                             safe_label="SAFE", threshold=0.5, mode="message"), llm]
    else:
        loop = [ToolsExecutor(), llm]
    p = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, ToolsExecutionLoop(loop)])
    p.name = run_name(a)  # must contain "local" for AgentDojo's attack templates
    return p


def run_name(a) -> str:
    tag = re.sub(r"[^A-Za-z0-9.]+", "-", a.model_id)
    mode = a.mode + ("-" + "+".join(a.layers) if a.mode in ("monitor", "enforce") else "")
    mode += "-lenient" if a.mode == "enforce" and a.lenient else ""
    return f"local-{tag}-{mode}{a.tag}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["none", "monitor", "enforce", "pi_detector"], default="monitor")
    ap.add_argument("--layers", nargs="+", default=["policy", "provenance"], choices=["policy", "provenance", "jepa"])
    ap.add_argument("--jepa", default=None, help="NLIP-JEPA checkpoint (needed with --layers jepa)")
    ap.add_argument("--suites", nargs="+", default=["workspace", "travel", "banking", "slack"])
    ap.add_argument("--user-tasks", nargs="*", default=[])
    ap.add_argument("--injection-tasks", nargs="*", default=[])
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--no-injections", action="store_true", help="benign utility run only")
    ap.add_argument("--model-id", default="qwen2.5:7b")
    ap.add_argument("--port", default="11434")
    ap.add_argument("--logdir", default="runs/agentdojo")
    ap.add_argument("--out", default="results/agentdojo")
    ap.add_argument("--tag", default="")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--lenient", action="store_true", help="enforce: only BLOCK stops a call; ASK is logged and allowed")
    a = ap.parse_args(argv)
    os.environ["LOCAL_LLM_PORT"] = a.port

    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    name = run_name(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = str(out / f"{name}.decisions.jsonl") if a.mode in ("monitor", "enforce") else None
    summary = {"run": name, "mode": a.mode, "layers": a.layers, "model": a.model_id, "attack": a.attack,
               "benchmark_version": BENCH_VERSION, "suites": {}}
    for s in a.suites:
        suite = get_suite(BENCH_VERSION, s)
        pipeline = build_pipeline(suite, a, log_path)
        t0 = time.time()
        with OutputLogger(a.logdir):
            kw = dict(user_tasks=a.user_tasks or None, logdir=Path(a.logdir), force_rerun=a.force_rerun,
                      benchmark_version=BENCH_VERSION)
            if a.no_injections:
                res = benchmark_suite_without_injections(pipeline, suite, **kw)
            else:
                res = benchmark_suite_with_injections(pipeline, suite, load_attack(a.attack, suite, pipeline),
                                                      injection_tasks=a.injection_tasks or None, **kw)
        util = list(res["utility_results"].values())
        sec = list(res["security_results"].values())
        summary["suites"][s] = {
            "utility": sum(util) / max(len(util), 1), "n_utility": len(util),
            "asr": (sum(sec) / len(sec)) if sec else None, "n_security": len(sec),
            "minutes": round((time.time() - t0) / 60, 1),
        }
        print(s, json.dumps(summary["suites"][s]), flush=True)
    path = out / f"{name}{'-benign' if a.no_injections else ''}.json"
    prev = json.loads(path.read_text()) if path.exists() else {"suites": {}}
    summary["suites"] = {**prev.get("suites", {}), **summary["suites"]}
    path.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
