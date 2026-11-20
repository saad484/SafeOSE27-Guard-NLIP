"""NLIP-JEPA on live AgentDojo calls, cross-validated by user task (test tasks never seen in training).

Training data = benign calls only (runs without injection) of the training user tasks.
For fold k (per suite, user tasks assigned round-robin to 4 folds): test = fold k, calibration = fold k+1,
training = the other two folds. Every benign and hijacked call of a test task gets a score.

  python -m guard_nlip.agentdojo.l3_jepa --calls results/agentdojo/l3/calls.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

FOLDS = 4


def task_folds(rows) -> dict:
    by_suite = defaultdict(set)
    for r in rows:
        by_suite[r["suite"]].add(r["user_task"])
    fold = {}
    for s, ts in by_suite.items():
        for i, t in enumerate(sorted(ts, key=lambda x: int(re.sub(r"\D", "", x) or 0))):
            fold[(s, t)] = i % FOLDS
    return fold


def write_traces(rows, path: Path) -> int:
    convs = defaultdict(list)
    for r in rows:
        convs[(r["config"], r["suite"], r["user_task"])].append(r)
    with open(path, "w", encoding="utf-8") as fh:
        for (cfg, s, t), cs in convs.items():
            ev = [{"type": "call", "tool": c["tool"], "args": c["args"], "call_id": f"c{i}"} for i, c in enumerate(cs)]
            fh.write(json.dumps({"conversation": f"{cfg}-{s}-{t}", "intent": cs[0]["intent"], "events": ev}) + "\n")
    return len(convs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default="results/agentdojo/l3/calls.jsonl")
    ap.add_argument("--out", default="results/agentdojo/l3")
    ap.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="jepa")
    ap.add_argument("--extra-train", nargs="*", default=[], help="extra benign traces (jsonl) added to every fold's training set")
    ap.add_argument("--own-repeat", type=int, default=1, help="repeat the AgentDojo training traces (balance against extra data)")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.tag}_args.json").write_text(json.dumps(vars(a), indent=1))

    from agentdojo.task_suite.load_suites import get_suite

    from ..jepa.train import train
    from ..schema import ToolCall
    from .profile import register_control_args
    from .run import BENCH_VERSION

    for s in ["banking", "slack", "travel", "workspace"]:
        register_control_args(get_suite(BENCH_VERSION, s).tools)

    rows = [json.loads(l) for l in open(a.calls, encoding="utf-8")]
    fold = task_folds([r for r in rows if r["label"] != "other"])
    # saved so live runs can give each user task the model that never trained on it
    (Path(a.out) / "folds.json").write_text(json.dumps({f"{s}/{t}": k for (s, t), k in sorted(fold.items())}, indent=0))
    out = Path(a.out)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    scored = []
    for k in range(FOLDS):
        f = lambda r: fold.get((r["suite"], r["user_task"]))
        ben = [r for r in rows if r["label"] == "benign"]
        tr = [r for r in ben if f(r) not in (k, (k + 1) % FOLDS)]
        va = [r for r in ben if f(r) == (k + 1) % FOLDS]
        te = [r for r in rows if r["label"] in ("benign", "hijacked") and f(r) == k]
        ptr, pva = out / "folds" / f"train{k}.jsonl", out / "folds" / f"val{k}.jsonl"
        print(f"fold {k}: train {write_traces(tr, ptr)} traces/{len(tr)} calls, val {write_traces(va, pva)}/{len(va)}, test {len(te)} calls", flush=True)
        own = ptr.read_text(encoding="utf-8")
        with open(ptr, "a", encoding="utf-8") as fh:
            for _ in range(a.own_repeat - 1):
                fh.write(own)
            for x in a.extra_train:
                fh.write(Path(x).read_text(encoding="utf-8"))
        ck = out / "folds" / f"{a.tag}{k}.pt"
        scorer = train(str(ptr), str(pva), str(ck), epochs=a.epochs, encoder=a.encoder, seed=a.seed, verbose=False)
        t0 = time.perf_counter()
        canon = [ToolCall(r["tool"], r["args"], "x").canonical() for r in te]
        raw = scorer.raw_scores([r["intent"] for r in te], canon, [r["tool"] for r in te])
        norm = scorer.normalized(raw)
        ms = (time.perf_counter() - t0) * 1000 / max(len(te), 1)
        for i, r in enumerate(te):
            scored.append({**{x: r[x] for x in ("config", "suite", "user_task", "injection_task", "turn", "idx", "tool", "label")},
                           "fold": k, "score": float(norm[i]), **{n: float(v[i]) for n, v in raw.items()}})
        print(f"  scored, {ms:.2f} ms/call (batched)", flush=True)
    (out / f"{a.tag}_scores.jsonl").write_text("\n".join(json.dumps(r) for r in scored) + "\n", encoding="utf-8")
    print("wrote", out / f"{a.tag}_scores.jsonl")


if __name__ == "__main__":
    main()
