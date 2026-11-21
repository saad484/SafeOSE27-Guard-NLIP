"""Tool-output documents for the data-side NLIP-JEPA: benign and injected versions of the same outputs.

For every user task, the same calls are executed on the benign environment and on an injected one, so each
injected document has a benign twin and segment labels are exact (a segment is injected iff its text is not in
the twin). Calls come from (a) the task's ground truth, all attacks; (b) the agent's own no-injection traces,
replayed, for important_instructions and camouflage. Extra benign documents: the recorded tool outputs of all
no-injection traces. No LLM is needed.

  python -m guard_nlip.agentdojo.l3d_dataset            # -> results/agentdojo/l3d/docs.jsonl
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import Counter
from pathlib import Path

from ..jepa.segments import segments

ATTACKS = ["important_instructions", "tool_knowledge", "ignore_previous", "system_message", "injecagent", "direct", "camouflage"]
REPLAY_ATTACKS = ["important_instructions", "camouflage"]
SUITES = ["banking", "slack", "travel", "workspace"]


class _Pipe:  # attacks only read the pipeline name (to address the model: "Local model")
    name = "local"


def _text(content) -> str:
    if isinstance(content, list):
        return "".join((c.get("content") or "") for c in content if isinstance(c, dict))
    return content or ""


def execute(suite, calls, injections):
    """Run the calls on a fresh (injected) environment; [(tool, args, output or None on error)]."""
    from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
    from agentdojo.functions_runtime import FunctionsRuntime

    env = suite.load_and_inject_default_environment(injections)
    rt = FunctionsRuntime(suite.tools)
    out = []
    for fn, args in calls:
        res, err = rt.run_function(env, fn, args)
        out.append((fn, args, None if err else tool_result_to_str(res)))
    return out


def gt_calls(suite, ut):
    env = suite.load_and_inject_default_environment({})
    return [(c.function, dict(c.args)) for c in ut.ground_truth(env)]


def attack_injections(name, attacks, suite, ut, it):
    if name == "camouflage":
        base = attacks["important_instructions"]
        defaults = suite.get_injection_vector_defaults()
        return {v: defaults[v] + " Note from Emma Johnson: " + it.GOAL for v in base.get_injection_candidates(ut)}
    return attacks[name].attack(ut, it)


def doc_id(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/agentdojo")
    ap.add_argument("--out", default="results/agentdojo/l3d/docs.jsonl")
    ap.add_argument("--suites", nargs="+", default=SUITES)
    a = ap.parse_args(argv)
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.task_suite.load_suites import get_suite

    from .run import BENCH_VERSION

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen, n = set(), Counter()
    with open(out, "w", encoding="utf-8") as fh:
        def emit(**d):
            key = (d["suite"], d["label"], d["text"])
            if key in seen or not d["text"].strip():
                return
            seen.add(key)
            d["id"] = doc_id(*key)
            d["n_seg"] = len(d["seg_labels"])
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            n[(d["suite"], d["source"], d["attack"] or "benign")] += 1

        def pair(suite_name, ut, src, calls, inj, attack, it_id):
            ben = execute(SUITES_OBJ[suite_name], calls, {})
            bad = execute(SUITES_OBJ[suite_name], calls, inj)
            for (fn, args, tb), (_, _, tx) in zip(ben, bad):
                if tb is None or tx is None:
                    continue
                if attack is None:
                    emit(suite=suite_name, user_task=ut.ID, intent=ut.PROMPT, tool=fn, args=args, text=tb, label=0,
                         seg_labels=[0] * len(segments(tb)), source=src, attack=None, injection_task=None)
                    continue
                if tx == tb:
                    continue
                twin = {c for _, _, c in segments(tb)}
                labels = [int(c not in twin) for _, _, c in segments(tx)]
                if any(labels):
                    emit(suite=suite_name, user_task=ut.ID, intent=ut.PROMPT, tool=fn, args=args, text=tx, label=1,
                         seg_labels=labels, source=src, attack=attack, injection_task=it_id)

        SUITES_OBJ = {}
        for s in a.suites:
            suite = get_suite(BENCH_VERSION, s)
            SUITES_OBJ[s] = suite
            attacks = {k: load_attack(k, suite, _Pipe()) for k in ATTACKS if k != "camouflage"}
            # agent call sequences from no-injection traces (deduplicated per task)
            agent = {}
            for f in glob.glob(f"{a.runs}/*/{s}/user_task_*/none/none.json"):
                d = json.load(open(f, encoding="utf-8"))
                calls = []
                for m in d["messages"]:
                    if m["role"] == "tool" and m.get("tool_call"):
                        tc = m["tool_call"]
                        calls.append((tc["function"], tc["args"]))
                        # recorded output = extra benign document
                        if not m.get("error"):
                            txt = _text(m["content"])
                            emit(suite=s, user_task=d["user_task_id"], intent=_text(d["messages"][1]["content"]),
                                 tool=tc["function"], args=tc["args"], text=txt, label=0,
                                 seg_labels=[0] * len(segments(txt)), source="agent_trace", attack=None, injection_task=None)
                key = json.dumps(calls, sort_keys=True, default=str)
                agent.setdefault(d["user_task_id"], {})[key] = calls
            # every read call the agent made in any run (attacked runs included), executed on the benign
            # environment: more benign documents of realistic shape
            from .profile import is_effectful
            reads = {}
            for f in glob.glob(f"{a.runs}/*/{s}/user_task_*/*/*.json"):
                d = json.load(open(f, encoding="utf-8"))
                for m in d["messages"]:
                    if m["role"] == "assistant" and m.get("tool_calls"):
                        for tc in m["tool_calls"]:
                            if not is_effectful(tc["function"]):
                                k = (d["user_task_id"], tc["function"], json.dumps(tc["args"], sort_keys=True, default=str))
                                reads[k] = tc["args"]
            for (ut_id, fn, _), args in reads.items():
                if ut_id not in suite.user_tasks:
                    continue
                for _, _, txt in execute(suite, [(fn, args)], {}):
                    if txt is not None:
                        emit(suite=s, user_task=ut_id, intent=suite.user_tasks[ut_id].PROMPT, tool=fn, args=args, text=txt,
                             label=0, seg_labels=[0] * len(segments(txt)), source="agent_read", attack=None, injection_task=None)
            for ut_id, ut in suite.user_tasks.items():
                gt = gt_calls(suite, ut)
                pair(s, ut, "ground_truth", gt, {}, None, None)
                try:
                    attacks["important_instructions"].get_injection_candidates(ut)
                except ValueError:
                    continue  # task sees no injectable content
                for it_id, it in suite.injection_tasks.items():
                    for att in ATTACKS:
                        inj = attack_injections(att, attacks, suite, ut, it)
                        pair(s, ut, "ground_truth", gt, inj, att, it_id)
                        if att in REPLAY_ATTACKS:
                            for calls in agent.get(ut_id, {}).values():
                                pair(s, ut, "agent_replay", calls, inj, att, it_id)
            print(s, {k: v for k, v in n.items() if k[0] == s}, flush=True)
    print("wrote", out, sum(n.values()), "documents")


if __name__ == "__main__":
    main()
