"""Train NLIP-JEPA on benign traces and calibrate thresholds on held-out benign traces.

  python -m guard_nlip.jepa.train --train data/train.jsonl --val data/val.jsonl --out models/jepa.pt
  python -m guard_nlip.jepa.train ... --lam 0          # ablation: no SIGReg
  python -m guard_nlip.jepa.train ... --no-tool-head   # ablation: prediction loss + SIGReg only
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch

from ..schema import ToolCall
from .model import TOOLS, HashTokenizer, JEPAConfig, JEPAScorer, NLIPJEPA, effective_rank, jepa_loss


def load_pairs(path: str) -> list[tuple[str, str, str, list[str]]]:
    pairs = []
    with open(path) as f:
        for line in f:
            t = json.loads(line)
            calls = [e for e in t["events"] if e["type"] == "call"]
            used = sorted({c["tool"] for c in calls})
            for c in calls:
                if c.get("malicious"):
                    continue
                canon = ToolCall(c["tool"], c["args"], c["call_id"]).canonical()
                pairs.append((t["intent"], canon, c["tool"], used))
    return pairs


def _batch(tok_cache, pairs, idx):
    def pack(lists):
        ids, offs, pos = [], [], 0
        for x in lists:
            offs.append(pos)
            ids.extend(x)
            pos += len(x)
        return torch.tensor(ids), torch.tensor(offs)

    ctx = pack([tok_cache[pairs[i][0]] for i in idx])
    tgt = pack([tok_cache[pairs[i][1]] for i in idx])
    tool = torch.tensor([TOOLS.index(pairs[i][2]) for i in idx])
    multi = torch.zeros(len(idx), len(TOOLS))
    for r, i in enumerate(idx):
        for t in pairs[i][3]:
            multi[r, TOOLS.index(t)] = 1.0
    return ctx, tgt, tool, multi


def train(train_path, val_path, out, epochs=25, bs=256, lr=2e-3, lam=0.05, mu=0.5, dim=64,
          tool_head=True, seed=0, q=0.995, verbose=True) -> JEPAScorer:
    torch.manual_seed(seed)
    random.seed(seed)
    cfg = JEPAConfig(dim=dim, tool_head=tool_head)
    model = NLIPJEPA(cfg)
    tok = HashTokenizer(cfg.buckets)
    tr, va = load_pairs(train_path), load_pairs(val_path)
    cache = {s: tok(s) for p in tr + va for s in (p[0], p[1])}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = list(range(len(tr)))
        random.shuffle(order)
        logs = []
        for s in range(0, len(order), bs):
            ctx, tgt, tool, multi = _batch(cache, tr, order[s : s + bs])
            z_c, z_t, z_hat, logits = model(ctx, tgt, tool)
            loss, parts = jepa_loss(z_c, z_t, z_hat, logits, multi, lam, mu if tool_head else 0.0, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            logs.append(parts)
        if verbose and (ep % 5 == 4 or ep == 0):
            avg = {k: sum(l[k] for l in logs) / len(logs) for k in logs[0]}
            print(f"epoch {ep + 1:3d}  " + "  ".join(f"{k}={v:.4f}" for k, v in avg.items()) + f"  ({time.time() - t0:.0f}s)")

    # ---- calibration on held-out benign calls
    model.eval()
    scorer = JEPAScorer(model, {}, tok)
    raw = scorer.raw_scores([p[0] for p in va], [p[1] for p in va], [p[2] for p in va])
    calib = {k: float(torch.quantile(v, q)) for k, v in raw.items()}
    scorer.calib = calib
    with torch.no_grad():
        ctx, tgt, tool, _ = _batch(cache, va, list(range(len(va))))
        z_c, z_t, _, _ = model(ctx, tgt, tool)
    diag = {"eff_rank_ctx": effective_rank(z_c), "eff_rank_tgt": effective_rank(z_t),
            "std_tgt": float(z_t.std(0).mean()), "dim": dim, "lam": lam, "mu": mu if tool_head else 0.0,
            "calib": calib, "train_pairs": len(tr), "val_pairs": len(va), "train_seconds": round(time.time() - t0, 1)}
    if verbose:
        print(json.dumps(diag, indent=1))
    scorer.diagnostics = diag
    if out:
        scorer.save(out)
    return scorer


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="models/jepa.pt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--no-tool-head", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    train(a.train, a.val, a.out, a.epochs, lam=a.lam, mu=a.mu, dim=a.dim, tool_head=not a.no_tool_head, seed=a.seed)


if __name__ == "__main__":
    main()
