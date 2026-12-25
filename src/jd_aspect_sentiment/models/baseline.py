"""对比基线：多数类与 TF-IDF + 逻辑回归（纯 NumPy 实现）。"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..data.lexicon import POLARITIES
from .bert_encoder import LABEL_TO_ID, _softmax

LABEL_TO_IDX = LABEL_TO_ID


class TfidfLogisticRegression:
    def __init__(self, lr: float = 5.0, epochs: int = 100, seed: int = 20261012,
                 min_df: int = 2, max_features: int | None = None,
                 class_weight: bool = False):
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.min_df = min_df
        self.max_features = max_features
        self.class_weight = class_weight
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.W: np.ndarray = np.zeros((0, 3))
        self.b: np.ndarray = np.zeros(3)

    @staticmethod
    def _features(text: str) -> list[str]:
        chars = [ch for ch in str(text) if not ch.isspace()]
        grams = list(chars) + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
        return grams

    def _transform(self, texts: list[str]) -> np.ndarray:
        n, V = len(texts), len(self.vocab)
        X = np.zeros((n, V), dtype=np.float64)
        for i, text in enumerate(texts):
            feats = Counter(self._features(text))
            for tok, c in feats.items():
                j = self.vocab.get(tok)
                if j is not None:
                    X[i, j] = (1.0 + np.log(c)) * self.idf[j]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(norms, 1e-12)

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfLogisticRegression":
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(self._features(t)))
        kept = sorted(w for w, c in df.items() if c >= self.min_df)
        if self.max_features and len(kept) > self.max_features:
            kept = [w for w, _ in sorted(df.items(), key=lambda kv: -kv[1])[: self.max_features]]
            kept = sorted(kept)
        self.vocab = {w: i for i, w in enumerate(kept)}
        N = len(texts)
        self.idf = np.array([np.log((N + 1) / (df[w] + 1)) + 1.0 for w in kept], dtype=np.float64)
        X = self._transform(texts)
        y = np.array([LABEL_TO_IDX[l] for l in labels], dtype=np.int64)
        counts = np.bincount(y, minlength=3).astype(np.float64)
        if self.class_weight:
            weights = N / (3.0 * np.maximum(counts, 1.0))
            sample_w = weights[y] / (weights * counts).sum()
        else:
            sample_w = np.full(N, 1.0 / N)
        V = len(self.vocab)
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0, 0.01, size=(V, 3))
        self.b = np.zeros(3)
        for _ in range(self.epochs):
            probs = _softmax(X @ self.W + self.b)
            probs[np.arange(N), y] -= 1.0
            probs *= sample_w[:, None]
            self.W -= self.lr * (X.T @ probs + 0.001 * self.W)
            self.b -= self.lr * probs.sum(axis=0)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        if not self.vocab:
            raise RuntimeError("基线模型尚未训练")
        probs = _softmax(self._transform(texts) @ self.W + self.b)
        return [POLARITIES[int(i)] for i in np.argmax(probs, axis=1)]


def majority_predict(train_labels: list[str], n: int) -> list[str]:
    majority = Counter(train_labels).most_common(1)[0][0]
    return [majority] * n
