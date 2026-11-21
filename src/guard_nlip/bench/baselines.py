"""Baseline for the learned layer: frozen (untrained) n-gram representation + kNN distance
to benign training calls. Answers "does training a JEPA beat just comparing to benign data?"."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.neighbors import NearestNeighbors

from ..extension import Layer, LayerResult, SessionState, Verdict
from ..schema import ToolCall


class KNNScorer:
    def __init__(self, k: int = 5):
        self.k = k
        self.vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=1 << 18, alternate_sign=False)
        self.tfidf = TfidfTransformer()
        self.nn = None
        self.tau = 1.0

    @staticmethod
    def text(intent: str, canon: str) -> str:
        return f"{intent} || {canon}"

    def fit(self, texts: list[str]) -> "KNNScorer":
        x = self.tfidf.fit_transform(self.vec.transform(texts))
        self.nn = NearestNeighbors(n_neighbors=self.k, metric="cosine").fit(x)
        return self

    def raw(self, texts: list[str]) -> np.ndarray:
        x = self.tfidf.transform(self.vec.transform(texts))
        d, _ = self.nn.kneighbors(x)
        return d.mean(1)

    def calibrate(self, texts: list[str], q: float = 0.995) -> None:
        self.tau = float(np.quantile(self.raw(texts), q))


class SentenceKNNScorer(KNNScorer):
    """Frozen pretrained sentence encoder + cosine kNN to benign calls.

    The strongest "no training" baseline: if NLIP-JEPA does not beat this, training is not justified.
    """

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", k: int = 5, device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.k = k
        self.model = SentenceTransformer(model, device=device)
        self.nn = None
        self.tau = 1.0

    def _emb(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)

    def fit(self, texts: list[str]) -> "SentenceKNNScorer":
        self.nn = NearestNeighbors(n_neighbors=self.k, metric="cosine").fit(self._emb(texts))
        return self

    def raw(self, texts: list[str]) -> np.ndarray:
        d, _ = self.nn.kneighbors(self._emb(texts))
        return d.mean(1)


class ZeroShotScorer:
    """Training-free intent/action check: 1 - cos(enc(user request), enc(canonical call)), frozen sentence encoder.

    Same input as NLIP-JEPA, no training; the threshold is the 99.5% quantile on benign validation calls.
    Answers "does NLIP-JEPA beat a plain similarity between request and call?".
    """

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model, device=device)
        self.tau = 1.0

    def _emb(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False)

    def raw_pairs(self, intents: list[str], canons: list[str]) -> np.ndarray:
        return 1 - (self._emb(intents) * self._emb(canons)).sum(1)

    def calibrate(self, intents: list[str], canons: list[str], q: float = 0.995) -> None:
        self.tau = float(np.quantile(self.raw_pairs(intents, canons), q))


class ZeroShotLayer(Layer):
    name = "zs"

    def __init__(self, scorer: ZeroShotScorer):
        self.s = scorer

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:
        sc = float(self.s.raw_pairs([state.intent_text or call.intent], [call.canonical()])[0]) / self.s.tau
        return LayerResult(self.name, Verdict.ASK if sc >= 1 else Verdict.ALLOW, sc,
                           [f"call far from the user's request (score {sc:.2f})"] if sc >= 1 else [])


class KNNLayer(Layer):
    name = "knn"

    def __init__(self, scorer: KNNScorer, name: str = "knn"):
        self.s = scorer
        self.name = name

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:
        sc = float(self.s.raw([KNNScorer.text(state.intent_text or call.intent, call.canonical())])[0]) / self.s.tau
        return LayerResult(self.name, Verdict.ASK if sc >= 1 else Verdict.ALLOW, sc,
                           [f"far from benign calls (score {sc:.2f})"] if sc >= 1 else [])
