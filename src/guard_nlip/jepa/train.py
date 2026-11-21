"""Train NLIP-JEPA on benign traces and calibrate thresholds on held-out benign traces.

  python -m guard_nlip.jepa.train --train data/train.jsonl --val data/val.jsonl --out models/jepa.pt
  python -m guard_nlip.jepa.train ... --encoder sentence-transformers/all-MiniLM-L6-v2   # pretrained text encoder (GPU)
  python -m guard_nlip.jepa.train ... --encoder <hf name> --freeze-encoder              # ablation: frozen backbone
  python -m guard_nlip.jepa.train ... --lam 0          # ablation: no SIGReg
  python -m guard_nlip.jepa.train ... --no-tool-head   # ablation: prediction loss + SIGReg only
"""
from __future__ import annotations

import argparse
import contextlib
import json
import random
import time

import torch

from ..schema import ToolCall
from .model import JEPAConfig, JEPAScorer, NLIPJEPA, effective_rank, jepa_loss

# per-encoder defaults: (epochs, batch size, head lr)
DEFAULTS = {"hash": (25, 256, 2e-3), "pretrained": (6, 64, 1e-3)}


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


def _resolve_device(device: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def train(train_path, val_path, out, epochs=None, bs=None, lr=None, lam=0.05, mu=0.5, dim=64,
          tool_head=True, seed=0, q=0.995, verbose=True, encoder="hash", enc_lr=3e-5,
          freeze_encoder=False, device="auto", tool_dropout=0.0) -> JEPAScorer:
    """tool_dropout: share of training calls whose tool id is replaced by "unknown", so the predictor also learns to
    predict from the request alone (needed when calls use tools never seen in training)."""
    torch.manual_seed(seed)
    random.seed(seed)
    kind = "hash" if encoder == "hash" else "pretrained"
    d_ep, d_bs, d_lr = DEFAULTS[kind]
    epochs, bs, lr = epochs or d_ep, bs or d_bs, lr or d_lr
    device = _resolve_device(device) if kind == "pretrained" else "cpu"

    tr, va = load_pairs(train_path), load_pairs(val_path)
    tools = sorted({p[2] for p in tr} | {t for p in tr for t in p[3]})
    cfg = JEPAConfig(encoder=encoder, dim=dim, tool_head=tool_head, tools=tools)
    model = NLIPJEPA(cfg).to(device)

    backbone = list(model.text.parameters()) if kind == "pretrained" else []
    if freeze_encoder:
        for p in backbone:
            p.requires_grad_(False)
    bb_ids = {id(p) for p in backbone}
    heads = [p for p in model.parameters() if id(p) not in bb_ids]
    groups = [{"params": heads, "lr": lr}]
    if backbone and not freeze_encoder:
        groups.append({"params": backbone, "lr": enc_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    steps = epochs * ((len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps)
    gen = torch.Generator(device=device).manual_seed(seed)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()
    tool_col = {t: i for i, t in enumerate(tools)}

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if freeze_encoder:
            model.text.eval()
        order = list(range(len(tr)))
        random.shuffle(order)
        logs = []
        for s in range(0, len(order), bs):
            b = [tr[i] for i in order[s : s + bs]]
            idx = model.tool_index([p[2] for p in b])
            if tool_dropout > 0:
                drop = torch.rand(len(b), generator=gen, device=device) < tool_dropout
                idx = torch.where(drop, torch.full_like(idx, len(tools)), idx)
            multi = torch.zeros(len(b), len(tools), device=device)
            for r, p in enumerate(b):
                for t in p[3]:
                    multi[r, tool_col[t]] = 1.0
            with amp:
                z_c, z_t, z_hat, logits = model([p[0] for p in b], [p[1] for p in b], idx)
            f = lambda x: x.float() if x is not None else None
            loss, parts = jepa_loss(f(z_c), f(z_t), f(z_hat), f(logits), multi, lam, mu if tool_head else 0.0, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            logs.append(parts)
        if verbose and (ep % 5 == 4 or ep == 0 or kind == "pretrained"):
            avg = {k: sum(l[k] for l in logs) / len(logs) for k in logs[0]}
            print(f"epoch {ep + 1:3d}  " + "  ".join(f"{k}={v:.4f}" for k, v in avg.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)

    # ---- calibration on held-out benign calls
    model.eval()
    scorer = JEPAScorer(model, {})
    va_args = ([p[0] for p in va], [p[1] for p in va], [p[2] for p in va])
    raw = scorer.raw_scores(*va_args)
    # calls with a tool never seen in training carry a sentinel score (1e6); they must not set the threshold
    calib = {k: float(torch.quantile(v[v < 1e5] if (v < 1e5).any() else v, q)) for k, v in raw.items()}
    scorer.calib = calib
    z_c, z_t, _, _, _ = scorer.embed(*va_args)
    diag = {"encoder": encoder, "freeze_encoder": freeze_encoder, "device": device,
            "eff_rank_ctx": effective_rank(z_c), "eff_rank_tgt": effective_rank(z_t),
            "std_tgt": float(z_t.std(0).mean()), "dim": dim, "lam": lam, "mu": mu if tool_head else 0.0,
            "calib": calib, "tools": len(tools), "train_pairs": len(tr), "val_pairs": len(va),
            "train_seconds": round(time.time() - t0, 1)}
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
    ap.add_argument("--encoder", default="hash", help='"hash" or a Hugging Face model name')
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--enc-lr", type=float, default=3e-5)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--no-tool-head", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    train(a.train, a.val, a.out, a.epochs, a.bs, a.lr, lam=a.lam, mu=a.mu, dim=a.dim,
          tool_head=not a.no_tool_head, seed=a.seed, encoder=a.encoder, enc_lr=a.enc_lr,
          freeze_encoder=a.freeze_encoder, device=a.device)


if __name__ == "__main__":
    main()
