"""NLIP-JEPA: an intent -> action joint-embedding predictive model with SIGReg.

  context encoder  f_c : user intent text            -> z_c  (R^d)
  target encoder   f_t : canonical tool call text    -> z_t  (R^d)
  predictor        g   : (z_c, tool id)              -> z_hat (R^d)

  loss = (1 - lam) * ||z_hat - z_t||^2  +  lam * (SIGReg(z_c) + SIGReg(z_t)) / 2
         [+ mu * BCE(tool_head(z_c), tools used for this intent)]   (optional aux)

SIGReg (from LeJEPA, Balestriero & LeCun 2025) pushes embeddings toward an
isotropic Gaussian with an Epps-Pulley test on random 1-D projections. It removes
the need for stop-gradient / EMA teachers to avoid collapse.

Trained on benign traces only. At run time the anomaly score is the prediction
error: "this call is not what this user request implies".
"""
from __future__ import annotations

import re
import zlib
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

TOOLS = ["web_fetch", "read_file", "send_email", "run_sql", "run_shell"]
_TOK = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


class HashTokenizer:
    """Words, word bigrams and character 3-5 grams, hashed into a fixed vocabulary.

    Needs no downloads, which keeps the extension self-contained and fast.
    """

    def __init__(self, buckets: int = 1 << 16, max_chars: int = 1000):
        self.buckets = buckets
        self.max_chars = max_chars

    def __call__(self, text: str) -> list[int]:
        words = _TOK.findall((text or "").lower()[: self.max_chars])
        feats = [f"w:{w}" for w in words]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            if len(w) >= 3 and w.isalnum():
                p = f"<{w}>"
                for n in (3, 4, 5):
                    feats += [p[i : i + n] for i in range(len(p) - n + 1)]
        return [zlib.crc32(f.encode()) % self.buckets for f in feats] or [0]

    def batch(self, texts: list[str], device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
        ids, offsets, pos = [], [], 0
        for t in texts:
            x = self(t)
            offsets.append(pos)
            ids.extend(x)
            pos += len(x)
        return (torch.tensor(ids, dtype=torch.long, device=device),
                torch.tensor(offsets, dtype=torch.long, device=device))


@dataclass
class JEPAConfig:
    buckets: int = 1 << 16
    emb: int = 128
    hidden: int = 256
    dim: int = 64
    tool_dim: int = 32
    tool_head: bool = True


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class NLIPJEPA(nn.Module):
    def __init__(self, cfg: JEPAConfig = JEPAConfig()):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.EmbeddingBag(cfg.buckets, cfg.emb, mode="mean")
        self.ctx = _mlp(cfg.emb, cfg.hidden, cfg.dim)
        self.tgt = _mlp(cfg.emb, cfg.hidden, cfg.dim)
        self.tool_emb = nn.Embedding(len(TOOLS), cfg.tool_dim)
        self.pred = _mlp(cfg.dim + cfg.tool_dim, cfg.hidden, cfg.dim)
        self.tool_head = nn.Linear(cfg.dim, len(TOOLS)) if cfg.tool_head else None

    def encode_ctx(self, ids, offsets):
        return self.ctx(self.emb(ids, offsets))

    def encode_tgt(self, ids, offsets):
        return self.tgt(self.emb(ids, offsets))

    def predict(self, z_c, tool_idx):
        return self.pred(torch.cat([z_c, self.tool_emb(tool_idx)], dim=-1))

    def forward(self, ctx, tgt, tool_idx):
        z_c = self.encode_ctx(*ctx)
        z_t = self.encode_tgt(*tgt)
        z_hat = self.predict(z_c, tool_idx)
        logits = self.tool_head(z_c) if self.tool_head is not None else None
        return z_c, z_t, z_hat, logits


def sigreg(z: torch.Tensor, num_slices: int = 256, knots: int = 17, generator=None) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (Epps-Pulley statistic on random slices)."""
    n, d = z.shape
    a = torch.randn(d, num_slices, generator=generator, device=z.device)
    a = a / a.norm(dim=0, keepdim=True)
    t = torch.linspace(-5, 5, knots, device=z.device)
    phi = torch.exp(-0.5 * t ** 2)                     # characteristic function of N(0,1)
    proj = (z @ a).unsqueeze(-1) * t                    # n, slices, knots
    ecf_re = torch.cos(proj).mean(0)
    ecf_im = torch.sin(proj).mean(0)
    err = ((ecf_re - phi) ** 2 + ecf_im ** 2) * phi    # weighted |ecf - cf|^2
    return (torch.trapezoid(err, t, dim=-1) * n).mean()


def jepa_loss(z_c, z_t, z_hat, logits, tool_targets, lam: float, mu: float, generator=None):
    pred = F.mse_loss(z_hat, z_t)
    reg = (sigreg(z_c, generator=generator) + sigreg(z_t, generator=generator)) / 2 if lam > 0 else z_c.new_zeros(())
    aux = F.binary_cross_entropy_with_logits(logits, tool_targets) if (logits is not None and mu > 0) else z_c.new_zeros(())
    total = (1 - lam) * pred + lam * reg + mu * aux
    return total, {"pred": pred.item(), "sigreg": reg.item(), "aux": aux.item()}


def effective_rank(z: torch.Tensor) -> float:
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


# ---------------------------------------------------------------- scorer

class JEPAScorer:
    """Loaded model + benign calibration; turns a call into anomaly scores."""

    def __init__(self, model: NLIPJEPA, calib: dict, tokenizer: HashTokenizer | None = None):
        self.model = model.eval()
        self.calib = calib
        self.tok = tokenizer or HashTokenizer(model.cfg.buckets)

    @torch.no_grad()
    def raw_scores(self, intents: list[str], calls: list[str], tools: list[str]) -> dict[str, torch.Tensor]:
        ctx = self.tok.batch(intents)
        tgt = self.tok.batch(calls)
        idx = torch.tensor([TOOLS.index(t) if t in TOOLS else 0 for t in tools])
        z_c, z_t, z_hat, logits = self.model(ctx, tgt, idx)
        out = {"pred_err": ((z_hat - z_t) ** 2).mean(-1)}
        if logits is not None:
            out["tool_nll"] = F.softplus(-logits.gather(1, idx[:, None]).squeeze(1))  # -log sigmoid
        return out

    def normalized(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
        """score / benign threshold for each signal, max over signals (>1 = alarm)."""
        parts = [raw[k] / self.calib[k] for k in raw if k in self.calib and self.calib[k] > 0]
        return torch.stack(parts).max(0).values

    def save(self, path: str) -> None:
        torch.save({"cfg": asdict(self.model.cfg), "state": self.model.state_dict(), "calib": self.calib}, path)

    @classmethod
    def load(cls, path: str) -> "JEPAScorer":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        m = NLIPJEPA(JEPAConfig(**blob["cfg"]))
        m.load_state_dict(blob["state"])
        return cls(m, blob["calib"])
