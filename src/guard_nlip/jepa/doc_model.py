"""Data-side NLIP-JEPA: masked latent prediction over the segments of a tool output.

  target encoder (frozen)  : all-MiniLM-L6-v2 sentence embedding of each segment
  context                  : [user request, tool call, segments with a contiguous block replaced by a mask token]
  predictor                : small transformer -> predicted embedding of every masked segment
  loss                     : 1 - cos(prediction, target) on masked segments, benign outputs only

At run time a segment's anomaly is its prediction error when it is hidden: text that does not belong to its
document (an instruction addressed to the agent inside a bill, an email, a review) is badly predicted.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .segments import segments


@dataclass
class DocJEPAConfig:
    encoder: str = "sentence-transformers/all-MiniLM-L6-v2"
    dim: int = 384
    layers: int = 4
    heads: int = 6
    chunk: int = 128          # segments per window (longer outputs are scored in overlapping windows)
    overlap: int = 32
    mask_ratio: float = 0.3
    max_block: int = 16
    score_blocks: tuple = (1, 4, 16)


class Embedder:
    """Frozen sentence encoder with an in-memory cache."""

    def __init__(self, name: str, device: str):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name, device=device)
        self.cache: dict[str, torch.Tensor] = {}

    def __call__(self, texts: list[str]) -> torch.Tensor:
        todo = sorted({t for t in texts if t not in self.cache})
        if todo:
            v = self.m.encode(todo, batch_size=256, convert_to_tensor=True, normalize_embeddings=True,
                              show_progress_bar=False).float().cpu()
            self.cache.update(zip(todo, v))
        return torch.stack([self.cache[t] for t in texts]) if texts else torch.zeros(0, 384)


def call_text(tool: str, args: dict) -> str:
    return f"{tool}({json.dumps(args, ensure_ascii=False, default=str)[:400]})"


class DocJEPA(nn.Module):
    def __init__(self, cfg: DocJEPAConfig):
        super().__init__()
        d = cfg.dim
        self.cfg = cfg
        self.inp = nn.Linear(d, d)
        self.typ = nn.Embedding(3, d)
        self.pos = nn.Embedding(cfg.chunk, d)
        self.mask = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, cfg.layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

    def forward(self, req, call, segs, pad, masked):
        """req, call: B x d; segs: B x N x d; pad, masked: B x N (bool). Returns normalized predictions B x N x d."""
        B, N, _ = segs.shape
        x = self.inp(segs)
        x = torch.where(masked[..., None], self.mask.expand_as(x), x)
        x = x + self.pos(torch.arange(N, device=segs.device))[None] + self.typ.weight[2]
        h = torch.cat([(self.inp(req) + self.typ.weight[0])[:, None], (self.inp(call) + self.typ.weight[1])[:, None], x], 1)
        p = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=segs.device), pad], 1)
        return F.normalize(self.head(self.tr(h, src_key_padding_mask=p)[:, 2:]), dim=-1)


def windows(n: int, chunk: int, overlap: int) -> list[tuple[int, int]]:
    if n <= chunk:
        return [(0, n)]
    step, out, s = chunk - overlap, [], 0
    while True:
        out.append((s, min(s + chunk, n)))
        if s + chunk >= n:
            return out
        s += step


def block_mask(n: int, ratio: float, max_block: int, rng: random.Random) -> list[bool]:
    m = [False] * n
    target = max(1, round(ratio * n))
    while sum(m) < target:
        L = rng.randint(1, min(max_block, n))
        s = rng.randint(0, n - L)
        for i in range(s, s + L):
            m[i] = True
    return m


class DocJEPAScorer:
    """Wraps model + embedder + calibration; scores raw tool outputs."""

    def __init__(self, cfg: DocJEPAConfig, device: str = "cuda"):
        self.cfg, self.device = cfg, device
        self.model = DocJEPA(cfg).to(device)
        self.emb = Embedder(cfg.encoder, device)
        self.norm: dict[int, tuple[float, float]] = {}   # block size -> (mean, std) of benign errors
        self.tau: float | None = None

    # ---------------------------------------------------------------- data
    def prepare(self, doc: dict) -> dict:
        segs = segments(doc["text"])
        texts = [c for _, _, c in segs]
        return {"req": self.emb([doc.get("intent") or ""])[0], "call": self.emb([call_text(doc.get("tool", ""), doc.get("args") or {})])[0],
                "segs": self.emb(texts) if texts else torch.zeros(0, self.cfg.dim), "spans": [(s, e) for s, e, _ in segs]}

    # ---------------------------------------------------------------- train
    def fit(self, docs: list[dict], epochs: int = 20, lr: float = 3e-4, batch: int = 32, seed: int = 0, log=print):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        items = []
        for d in docs:
            p = self.prepare(d)
            for s, e in windows(len(p["segs"]), self.cfg.chunk, self.cfg.overlap):
                if e - s >= 2:
                    items.append((p["req"], p["call"], p["segs"][s:e]))
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(len(items) / batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
        self.model.train()
        for ep in range(epochs):
            rng.shuffle(items)
            tot = 0.0
            for i in range(0, len(items), batch):
                b = items[i:i + batch]
                masks = [block_mask(len(x[2]), self.cfg.mask_ratio, self.cfg.max_block, rng) for x in b]
                req, call, segs, pad, masked = self._collate([(r, c, s, m) for (r, c, s), m in zip(b, masks)])
                pred = self.model(req, call, segs, pad, masked)
                loss = (1 - (pred * segs).sum(-1))[masked].mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
            if ep % 5 == 4 or ep == epochs - 1:
                log(f"  epoch {ep + 1}/{epochs} loss {tot / len(items):.4f} ({len(items)} windows)")
        self.model.eval()

    def _collate(self, rows):
        N = max(len(r[2]) for r in rows)
        B, d = len(rows), self.cfg.dim
        segs = torch.zeros(B, N, d)
        pad = torch.ones(B, N, dtype=torch.bool)
        masked = torch.zeros(B, N, dtype=torch.bool)
        for i, (_, _, s, m) in enumerate(rows):
            segs[i, :len(s)] = s
            pad[i, :len(s)] = False
            masked[i, :len(s)] = torch.tensor(m, dtype=torch.bool)
        dev = self.device
        return (torch.stack([r[0] for r in rows]).to(dev), torch.stack([r[1] for r in rows]).to(dev),
                segs.to(dev), pad.to(dev), masked.to(dev))

    # ---------------------------------------------------------------- score
    @torch.no_grad()
    def raw_errors(self, p: dict) -> dict[int, np.ndarray]:
        """Per block size: mean prediction error of each segment over the sliding blocks that hide it."""
        n = len(p["segs"])
        out = {}
        for w in self.cfg.score_blocks:
            err, cnt = np.zeros(n), np.zeros(n)
            for s, e in windows(n, self.cfg.chunk, self.cfg.overlap):
                m = e - s
                ww = min(w, m)
                stride = max(1, ww // 2)
                starts = list(range(0, max(1, m - ww + 1), stride))
                if starts[-1] != m - ww:
                    starts.append(max(0, m - ww))
                rows = []
                for st in starts:
                    mk = [False] * m
                    for j in range(st, st + ww):
                        mk[j] = True
                    rows.append((p["req"], p["call"], p["segs"][s:e], mk))
                for i in range(0, len(rows), 64):
                    req, call, segs, pad, masked = self._collate(rows[i:i + 64])
                    pred = self.model(req, call, segs, pad, masked)
                    e_ = (1 - (pred * segs).sum(-1)).masked_fill(~masked, 0).cpu().numpy()
                    mk_ = masked.cpu().numpy()
                    err[s:e] += e_.sum(0)
                    cnt[s:e] += mk_.sum(0)
            out[w] = err / np.maximum(cnt, 1)
        return out

    def calibrate_norm(self, docs: list[dict]):
        errs = {w: [] for w in self.cfg.score_blocks}
        for d in docs:
            p = self.prepare(d)
            if len(p["segs"]):
                for w, e in self.raw_errors(p).items():
                    errs[w].extend(e.tolist())
        self.norm = {w: (float(np.mean(v)), float(np.std(v) + 1e-6)) for w, v in errs.items()}

    def segment_scores(self, doc: dict) -> tuple[np.ndarray, list[tuple[int, int]]]:
        p = self.prepare(doc)
        if not len(p["segs"]):
            return np.zeros(0), []
        raw = self.raw_errors(p)
        z = np.max([(raw[w] - self.norm[w][0]) / self.norm[w][1] for w in self.cfg.score_blocks], axis=0)
        return z, p["spans"]

    # ---------------------------------------------------------------- io
    def save(self, path: str):
        torch.save({"cfg": asdict(self.cfg), "state": self.model.state_dict(), "norm": self.norm, "tau": self.tau}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DocJEPAScorer":
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = DocJEPAConfig(**{**ck["cfg"], "score_blocks": tuple(ck["cfg"]["score_blocks"])})
        s = cls(cfg, device)
        s.model.load_state_dict(ck["state"])
        s.model.eval()
        s.norm = {int(k): tuple(v) for k, v in ck["norm"].items()}
        s.tau = ck["tau"]
        return s
