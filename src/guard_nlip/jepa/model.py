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

import json
import re
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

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
    encoder: str = "hash"          # "hash" or a Hugging Face model name (e.g. sentence-transformers/all-MiniLM-L6-v2)
    max_len: int = 128             # token limit for the pretrained encoder
    buckets: int = 1 << 16
    emb: int = 128
    hidden: int = 256
    dim: int = 64
    tool_dim: int = 32
    tool_head: bool = True
    tools: list[str] = field(default_factory=lambda: list(TOOLS))


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class HashTextEncoder(nn.Module):
    """Hashed n-gram bag: no downloads, CPU-fast. The original NLIP-JEPA encoder."""

    def __init__(self, buckets: int, emb: int):
        super().__init__()
        self.tok = HashTokenizer(buckets)
        self.emb = nn.EmbeddingBag(buckets, emb, mode="mean")
        self.out_dim = emb
        self._cache: dict[str, list[int]] = {}

    def forward(self, texts: list[str]) -> torch.Tensor:
        ids, offsets, pos = [], [], 0
        for t in texts:
            x = self._cache.get(t)
            if x is None:
                x = self._cache[t] = self.tok(t)
            offsets.append(pos)
            ids.extend(x)
            pos += len(x)
        dev = self.emb.weight.device
        return self.emb(torch.tensor(ids, device=dev), torch.tensor(offsets, device=dev))


class HFTextEncoder(nn.Module):
    """Pretrained transformer with mean pooling, fine-tuned end to end.

    Pretraining gives robustness to request wordings never seen in the benign traces,
    which is where the hash encoder produces most of its false alarms.
    """

    def __init__(self, name: str, max_len: int = 128):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.net = AutoModel.from_pretrained(name)
        self.max_len = max_len
        self.out_dim = self.net.config.hidden_size

    def forward(self, texts: list[str]) -> torch.Tensor:
        dev = next(self.net.parameters()).device
        b = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(dev)
        h = self.net(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


class NLIPJEPA(nn.Module):
    def __init__(self, cfg: JEPAConfig | None = None):
        super().__init__()
        cfg = cfg or JEPAConfig()
        self.cfg = cfg
        self.text = HashTextEncoder(cfg.buckets, cfg.emb) if cfg.encoder == "hash" else HFTextEncoder(cfg.encoder, cfg.max_len)
        e = self.text.out_dim
        self.ctx = _mlp(e, cfg.hidden, cfg.dim)
        self.tgt = _mlp(e, cfg.hidden, cfg.dim)
        self.tool_emb = nn.Embedding(len(cfg.tools) + 1, cfg.tool_dim)   # last row = unknown tool
        self.pred = _mlp(cfg.dim + cfg.tool_dim, cfg.hidden, cfg.dim)
        self.tool_head = nn.Linear(cfg.dim, len(cfg.tools)) if cfg.tool_head else None
        self._tool_ix = {t: i for i, t in enumerate(cfg.tools)}

    @property
    def device(self) -> torch.device:
        return self.tool_emb.weight.device

    def tool_index(self, tools: list[str]) -> torch.Tensor:
        unk = len(self.cfg.tools)
        return torch.tensor([self._tool_ix.get(t, unk) for t in tools], device=self.device)

    def encode_ctx(self, texts: list[str]):
        return self.ctx(self.text(texts).float())

    def encode_tgt(self, texts: list[str]):
        return self.tgt(self.text(texts).float())

    def predict(self, z_c, tool_idx):
        return self.pred(torch.cat([z_c, self.tool_emb(tool_idx)], dim=-1))

    def forward(self, intents: list[str], calls: list[str], tool_idx: torch.Tensor):
        z_c = self.encode_ctx(intents)
        z_t = self.encode_tgt(calls)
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

    def __init__(self, model: NLIPJEPA, calib: dict, chunk: int = 256):
        self.model = model.eval()
        self.calib = calib
        self.chunk = chunk

    @torch.no_grad()
    def embed(self, intents: list[str], calls: list[str], tools: list[str]):
        """(z_c, z_t, z_hat, logits, tool_idx) on CPU, computed in chunks."""
        outs = []
        for s in range(0, len(intents), self.chunk):
            idx = self.model.tool_index(tools[s : s + self.chunk])
            z = self.model(intents[s : s + self.chunk], calls[s : s + self.chunk], idx)
            outs.append([x.float().cpu() if x is not None else None for x in z] + [idx.cpu()])
        return [torch.cat([o[i] for o in outs]) if outs[0][i] is not None else None for i in range(5)]

    @torch.no_grad()
    def raw_scores(self, intents: list[str], calls: list[str], tools: list[str]) -> dict[str, torch.Tensor]:
        z_c, z_t, z_hat, logits, idx = self.embed(intents, calls, tools)
        out = {"pred_err": ((z_hat - z_t) ** 2).mean(-1)}
        if logits is not None:
            known = idx < logits.shape[1]
            nll = F.softplus(-logits.gather(1, idx.clamp(max=logits.shape[1] - 1)[:, None]).squeeze(1))  # -log sigmoid
            out["tool_nll"] = torch.where(known, nll, torch.full_like(nll, 1e6))  # unseen tool = maximal surprise
        return out

    def normalized(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
        """score / benign threshold for each signal, max over signals (>1 = alarm)."""
        parts = [raw[k] / self.calib[k] for k in raw if k in self.calib and self.calib[k] > 0]
        return torch.stack(parts).max(0).values

    def save(self, path: str) -> None:
        torch.save({"cfg": asdict(self.model.cfg), "state": self.model.state_dict(), "calib": self.calib}, path)

    def save_pretrained(self, directory: str) -> None:
        """Pickle-free format for sharing (e.g. on the Hugging Face Hub): config.json + model.safetensors."""
        from safetensors.torch import save_file

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({"format": "guard-nlip-jepa/1", "cfg": asdict(self.model.cfg),
                                                   "calib": self.calib}, indent=1))
        save_file({k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()}, str(d / "model.safetensors"))

    @classmethod
    def load(cls, path: str, device: str = "auto") -> "JEPAScorer":
        """`path`: a .pt checkpoint (trained here), a directory with config.json + model.safetensors, or
        `hf://<user>/<repo>` on the Hugging Face Hub (downloaded once, then cached; safetensors only, no pickle)."""
        if path.startswith("hf://"):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path[len("hf://"):], allow_patterns=["config.json", "model.safetensors"])
        if Path(path).is_dir():
            from safetensors.torch import load_file

            meta = json.loads((Path(path) / "config.json").read_text())
            cfg, calib, state = meta["cfg"], meta["calib"], load_file(str(Path(path) / "model.safetensors"))
        else:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            cfg, calib, state = blob["cfg"], blob["calib"], blob["state"]
        m = NLIPJEPA(JEPAConfig(**cfg))
        state = {("text." + k if k.startswith("emb.") else k): v for k, v in state.items()}  # pre-encoder checkpoints
        m.load_state_dict(state)
        if device == "auto":
            device = "cuda" if (m.cfg.encoder != "hash" and torch.cuda.is_available()) else "cpu"
        return cls(m.to(device), calib)
