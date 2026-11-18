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


class KNNLayer(Layer):
    name = "knn"

    def __init__(self, scorer: KNNScorer):
        self.s = scorer

    def check(self, call: ToolCall, state: SessionState) -> LayerResult:
        sc = float(self.s.raw([KNNScorer.text(state.intent_text or call.intent, call.canonical())])[0]) / self.s.tau
        return LayerResult(self.name, Verdict.ASK if sc >= 1 else Verdict.ALLOW, sc,
                           [f"far from benign calls (score {sc:.2f})"] if sc >= 1 else [])
