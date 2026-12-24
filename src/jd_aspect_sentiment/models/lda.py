"""Collapsed Gibbs Sampling LDA 主题模型（纯 NumPy 实现，固定种子可复现）。"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..data.lexicon import ASPECTS
from ..data.preprocess import tokenize_for_lda


class LDAModel:
    def __init__(
        self,
        n_topics: int = 8,
        alpha: float = 0.1,
        beta: float = 0.01,
        n_iters: int = 30,
        seed: int = 20261012,
        min_df: int = 2,
    ):
        self.n_topics = n_topics
        self.alpha = alpha
        self.beta = beta
        self.n_iters = n_iters
        self.seed = seed
        self.min_df = min_df
        self.vocab: list[str] = []
        self.vocab_index: dict[str, int] = {}
        self.docs: list[list[int]] = []
        self.theta: np.ndarray | None = None
        self.phi: np.ndarray | None = None
        self.topic_words: list[list[str]] = []
        self.coherence: float = 0.0
        self.topic_aspects: list[str] = []
        self.topic_aspect_scores: list[float] = []

    def fit(self, texts: list[str]) -> "LDAModel":
        rng = np.random.default_rng(self.seed)
        tokenized = [tokenize_for_lda(t) for t in texts]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))
        kept = sorted(w for w, c in df.items() if c >= self.min_df)
        self.vocab = kept
        self.vocab_index = {w: i for i, w in enumerate(kept)}
        V, K, D = len(kept), self.n_topics, len(tokenized)
        if V == 0:
            raise ValueError("LDA 词表为空，请检查输入文本")
        if D < K:
            raise ValueError("文档数少于主题数 K")

        self.docs = [
            [self.vocab_index[w] for w in toks if w in self.vocab_index]
            for toks in tokenized
        ]
        self.docs = [d for d in self.docs if d]
        D = len(self.docs)

        n_dk = np.zeros((D, K), dtype=np.float64)
        n_kv = np.zeros((K, V), dtype=np.float64)
        n_k = np.zeros(K, dtype=np.float64)
        topics = [rng.integers(0, K, size=len(d)) for d in self.docs]

        for d, (doc, zs) in enumerate(zip(self.docs, topics)):
            for w, k in zip(doc, zs):
                n_dk[d, k] += 1
                n_kv[k, w] += 1
                n_k[k] += 1

        for _ in range(self.n_iters):
            for d, (doc, zs) in enumerate(zip(self.docs, topics)):
                for i, w in enumerate(doc):
                    old = zs[i]
                    n_dk[d, old] -= 1
                    n_kv[old, w] -= 1
                    n_k[old] -= 1
                    probs = (n_dk[d] + self.alpha) * (n_kv[:, w] + self.beta) / (n_k + V * self.beta)
                    total = probs.sum()
                    if total <= 0:
                        new = int(rng.integers(0, K))
                    else:
                        r = rng.random() * total
                        new = int(np.searchsorted(np.cumsum(probs), r, side="right"))
                        if new >= K:
                            new = K - 1
                    zs[i] = new
                    n_dk[d, new] += 1
                    n_kv[new, w] += 1
                    n_k[new] += 1

        self.theta = (n_dk + self.alpha) / (n_dk.sum(axis=1, keepdims=True) + K * self.alpha)
        self.phi = (n_kv + self.beta) / (n_kv.sum(axis=1, keepdims=True) + V * self.beta)
        self.topic_words = [
            [self.vocab[i] for i in np.argsort(-self.phi[k])[:10]]
            for k in range(K)
        ]
        self.coherence = self._uci_coherence(self.topic_words, self.docs, self.vocab_index)
        self._map_topics_to_aspects()
        return self

    @staticmethod
    def _uci_coherence(
        topic_words: list[list[str]], docs: list[list[int]], vocab_index: dict[str, int], topn: int = 10
    ) -> float:
        doc_sets = [set(d) for d in docs]
        df = Counter()
        for s in doc_sets:
            df.update(s)
        total, count = 0.0, 0
        D = max(1, len(docs))
        for words in topic_words:
            ids = [vocab_index[w] for w in words[:topn] if w in vocab_index]
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    co = sum(1 for s in doc_sets if ids[i] in s and ids[j] in s)
                    total += math.log((co + 1.0) * D / (df[ids[i]] * df[ids[j]] + 1e-9))
                    count += 1
        return round(total / max(1, count), 6)

    def _map_topics_to_aspects(self) -> None:
        aspect_keywords = {a.name: set(a.keywords) for a in ASPECTS}
        self.topic_aspects = []
        self.topic_aspect_scores = []
        for words in self.topic_words:
            joined = " ".join(words)
            best_name, best_score = "通用讨论", 0.0
            for name, kws in aspect_keywords.items():
                score = sum(len(kw) for kw in kws if kw in joined or kw in words)
                if score > best_score:
                    best_name, best_score = name, score
            self.topic_aspects.append(best_name)
            self.topic_aspect_scores.append(round(best_score, 3))

    def dominant_topic(self, text: str) -> int:
        if self.phi is None:
            raise RuntimeError("模型尚未训练")
        toks = [self.vocab_index[w] for w in tokenize_for_lda(text) if w in self.vocab_index]
        if not toks:
            return int(np.argmax(self.phi.sum(axis=1)))
        scores = np.zeros(self.n_topics, dtype=np.float64)
        for w in toks:
            scores += self.phi[:, w]
        return int(np.argmax(scores))

    def summary(self) -> dict:
        return {
            "n_topics": self.n_topics,
            "n_docs": len(self.docs),
            "vocab_size": len(self.vocab),
            "alpha": self.alpha,
            "beta": self.beta,
            "n_iters": self.n_iters,
            "uci_coherence": self.coherence,
            "topics": [
                {
                    "topic_id": k,
                    "aspect": self.topic_aspects[k],
                    "match_score": self.topic_aspect_scores[k],
                    "top_words": self.topic_words[k],
                }
                for k in range(self.n_topics)
            ],
        }
