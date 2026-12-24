"""LDA、BERT 式编码器与基线模型单元测试。"""

import numpy as np
import pytest

from jd_aspect_sentiment.data.lexicon import POLARITIES
from jd_aspect_sentiment.data.synthetic import generate_reviews
from jd_aspect_sentiment.models.baseline import TfidfLogisticRegression, majority_predict
from jd_aspect_sentiment.models.bert_encoder import (
    BertStyleClassifier, build_vocab, encode_texts,
)
from jd_aspect_sentiment.models.lda import LDAModel


def _toy_texts(n=120):
    rows, _ = generate_reviews(n, seed=123, noise_rate=0.0)
    return [r["content"] for r in rows]


def test_lda_outputs_shape_and_coherence():
    texts = _toy_texts(150)
    m = LDAModel(n_topics=4, n_iters=8, seed=7).fit(texts)
    s = m.summary()
    assert s["n_topics"] == 4
    assert s["vocab_size"] > 20
    assert m.phi.shape == (4, len(m.vocab))
    assert m.theta.shape == (len(m.docs), 4)
    np.testing.assert_allclose(m.theta.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(m.phi.sum(axis=1), 1.0, atol=1e-6)
    assert len(s["topics"]) == 4
    assert all(len(t["top_words"]) == 10 for t in s["topics"])
    assert s["uci_coherence"] > 0
    assert all(t["aspect"] in set(list(__import__("jd_aspect_sentiment.data.lexicon", fromlist=["ALL_ASPECT_NAMES"]).ALL_ASPECT_NAMES) + ["通用讨论"]) for t in s["topics"])


def test_lda_dominant_topic():
    texts = _toy_texts(100)
    m = LDAModel(n_topics=3, n_iters=6, seed=3).fit(texts)
    assert 0 <= m.dominant_topic("屏幕显示很细腻") < 3


def test_encode_texts_mask_and_special_tokens():
    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "屏": 4, "幕": 5}
    ids, mask = encode_texts(["屏幕", "未知字"], vocab, max_len=8)
    assert ids[0, 0] == 1 and ids[0, 1] == 4 and ids[0, 2] == 5 and ids[0, 3] == 2
    assert mask[0].sum() == 4
    assert ids[1, 1] == 3  # UNK
    assert mask[0, 4] == 0


def test_bert_gradient_check_exact():
    m = BertStyleClassifier(vocab_size=30, max_len=16, d_model=16, heads=2, layers=1, seed=1)
    errs = m.gradient_check(
        "屏幕显示很细腻续航很顶", "positive",
        ["L0_Wq", "L0_Wk", "L0_Wv", "L0_Wo", "L0_W1", "L0_W2", "L0_g1", "L0_g2", "Wc", "embed", "pos"],
        eps=1e-5,
    )
    assert all(v < 1e-2 for v in errs.values()), errs


def test_bert_learns_toy_classification():
    rows, golds = generate_reviews(600, seed=21, noise_rate=0.0)
    labeled = [g for g in golds if g.aspect != "其他"]
    texts = [g.text for g in labeled][:400]
    labels = [g.polarity for g in labeled][:400]
    vocab = build_vocab(texts)
    ids, mask = encode_texts(texts, vocab, 24)
    m = BertStyleClassifier(vocab_size=len(vocab), max_len=24, d_model=32, heads=2, layers=1, seed=5)
    m.fit(texts, labels, vocab=vocab, ids=ids, mask=mask, batch_size=32, epochs=6)
    preds = m.predict(texts[:100])
    assert set(preds) <= set(POLARITIES)
    from jd_aspect_sentiment.evaluation import classification_metrics
    met = classification_metrics(labels[:100], preds)
    assert met["accuracy"] > 0.75


def test_tfidf_baseline_and_majority():
    rows, golds = generate_reviews(400, seed=31, noise_rate=0.0)
    texts = [g.text for g in golds][:300]
    labels = [g.polarity for g in golds][:300]
    m = TfidfLogisticRegression(lr=3.0, epochs=40, seed=1).fit(texts, labels)
    preds = m.predict(texts[:60])
    assert len(preds) == 60
    assert set(preds) <= set(POLARITIES)
    maj = majority_predict(labels, 60)
    assert len(set(maj)) == 1
