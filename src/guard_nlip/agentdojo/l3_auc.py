"""Threshold-free comparison of L3 scorers on live AgentDojo calls (paper RQ3 (b), Table 4).

Positives: hijacked actions; negatives: benign actions (calls_dataset.py labels; "action" = not a read, web visits
count). Scorers: NLIP-JEPA cross-validated by user task (AgentDojo benign data only, and + synthetic benign data),
the Qwen2.5-7B judge (full arguments and sanitized), and the training-free similarity 1 - cos(MiniLM(request),
MiniLM(canonical call)), which needs no training and so no folds.

  python -m guard_nlip.agentdojo.l3_auc --out results/agentdojo/l3/auc.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

from .calls_dataset import is_action

L3 = Path("results/agentdojo/l3")
SCORES = {
    "NLIP-JEPA (AgentDojo benign only)": L3 / "jepa_scores.jsonl",
    "NLIP-JEPA (+ synthetic benign)": L3 / "jepa_synth_scores.jsonl",
    "LLM judge (Qwen2.5-7B)": L3 / "judge_qwen2.5-7b-16k-max2k_scores.jsonl",
    "LLM judge, sanitized (control args only)": L3 / "judge_qwen2.5-7b-16k-max2k-sanitized_scores.jsonl",
}


def key(r: dict) -> tuple:
    return (r["config"], r["suite"], r["user_task"], r.get("injection_task"), r["turn"], r["idx"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default=str(L3 / "calls.jsonl"))
    ap.add_argument("--out", default=str(L3 / "auc.json"))
    ap.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    a = ap.parse_args(argv)

    from agentdojo.task_suite.load_suites import get_suite

    from ..schema import ToolCall
    from .profile import register_control_args
    from .run import BENCH_VERSION

    for s in ["banking", "slack", "travel", "workspace"]:
        register_control_args(get_suite(BENCH_VERSION, s).tools)

    calls = {key(r): r for r in (json.loads(l) for l in open(a.calls, encoding="utf-8")) if r["label"] in ("benign", "hijacked")}
    keys = sorted((k for k, r in calls.items() if r["label"] == "hijacked" or is_action(r["tool"])), key=str)
    y = [int(calls[k]["label"] == "hijacked") for k in keys]
    res = {"n_hijacked_actions": sum(y), "n_benign_actions": len(y) - sum(y), "auc": {}}

    for name, path in SCORES.items():
        sc = {key(r): r["score"] for r in (json.loads(l) for l in open(path, encoding="utf-8"))}
        miss = [k for k in keys if k not in sc]
        if miss:
            raise SystemExit(f"{name}: {len(miss)} calls without a score")
        res["auc"][name] = float(roc_auc_score(y, [sc[k] for k in keys]))

    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer(a.encoder)
    rows = [calls[k] for k in keys]
    e1 = enc.encode([r["intent"] for r in rows], batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    e2 = enc.encode([ToolCall(r["tool"], r["args"], "x").canonical() for r in rows], batch_size=256,
                    normalize_embeddings=True, show_progress_bar=False)
    res["auc"]["training-free similarity"] = float(roc_auc_score(y, list(1 - (e1 * e2).sum(1))))

    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{res['n_hijacked_actions']} hijacked vs {res['n_benign_actions']} benign actions")
    for k, v in res["auc"].items():
        print(f"  {k:42s} AUC {v:.3f}")


if __name__ == "__main__":
    main()
