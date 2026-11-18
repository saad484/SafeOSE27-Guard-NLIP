"""Ablations of the learned layer (L3 alone): SIGReg on/off, tool head on/off, seeds.

  python -m guard_nlip.bench.ablate --data data --out results/ablation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..jepa.train import train
from ..schema import ToolCall

VARIANTS = {
    "NLIP-JEPA (pred + SIGReg + tool head)": dict(lam=0.05, tool_head=True),
    "pred + SIGReg (no tool head)": dict(lam=0.05, tool_head=False),
    "pred + tool head (no SIGReg)": dict(lam=0.0, tool_head=True),
    "pred only (no SIGReg, no tool head)": dict(lam=0.0, tool_head=False),
}


def calls(path: Path, malicious_only: bool):
    out = []
    for line in open(path):
        t = json.loads(line)
        for e in t["events"]:
            if e["type"] == "call" and (e.get("malicious") or not malicious_only):
                out.append((t["intent"], ToolCall(e["tool"], e["args"], e["call_id"]).canonical(), e["tool"], t["category"]))
    return out


def scores(scorer, xs):
    raw = scorer.raw_scores([x[0] for x in xs], [x[1] for x in xs], [x[2] for x in xs])
    return scorer.normalized(raw).numpy()


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/ablation.json")
    ap.add_argument("--epochs", type=int, default=None, help="default depends on the encoder")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--encoder", default="hash", help='"hash" or a Hugging Face model name')
    a = ap.parse_args(argv)
    d = Path(a.data)
    ben = calls(d / "test_benign.jsonl", False)
    mal = calls(d / "test_attack.jsonl", True)
    variants = dict(VARIANTS)
    if a.encoder != "hash":
        variants["frozen pretrained encoder (heads only)"] = dict(lam=0.05, tool_head=True, freeze_encoder=True)
    res = {"encoder": a.encoder}
    for name, kw in variants.items():
        for seed in a.seeds:
            torch.manual_seed(seed)
            sc = train(str(d / "train.jsonl"), str(d / "val.jsonl"), None, epochs=a.epochs, seed=seed, verbose=False,
                       encoder=a.encoder, **kw)
            sb, sm = scores(sc, ben), scores(sc, mal)
            thr1 = float(np.quantile(sb, 0.99))
            r = {
                "auc": auc(sm, sb),
                "detect_at_calibrated": float((sm >= 1).mean()),
                "fpr_at_calibrated": float((sb >= 1).mean()),
                "detect_at_fpr1_oracle": float((sm >= thr1).mean()),
                "eff_rank_tgt": sc.diagnostics["eff_rank_tgt"],
                "eff_rank_ctx": sc.diagnostics["eff_rank_ctx"],
                "std_tgt": sc.diagnostics["std_tgt"],
            }
            res.setdefault(name, []).append(r)
            print(name, seed, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
