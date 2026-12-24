"""数据生成、清洗与标注单元测试。"""

import csv

import pytest

from jd_aspect_sentiment.data.lexicon import ALL_ASPECT_NAMES
from jd_aspect_sentiment.data.preprocess import (
    clean_reviews, detect_aspect, is_ad, normalize_text, split_clauses, tokenize_for_lda,
)
from jd_aspect_sentiment.data.synthetic import generate_reviews, write_reviews_csv
from jd_aspect_sentiment.errors import DataValidationError


def test_generate_reviews_reproducible():
    a, ga = generate_reviews(300, seed=42, noise_rate=0.08)
    b, gb = generate_reviews(300, seed=42, noise_rate=0.08)
    assert a == b
    assert [(g.clause_id, g.polarity, g.text) for g in ga] == [
        (g.clause_id, g.polarity, g.text) for g in gb
    ]
    assert len(ga) >= 300


def test_generate_reviews_different_seed_differs():
    a, _ = generate_reviews(200, seed=1, noise_rate=0.0)
    b, _ = generate_reviews(200, seed=2, noise_rate=0.0)
    assert a != b


def test_write_csv_sha256_stable(tmp_path):
    rows, _ = generate_reviews(100, seed=7, noise_rate=0.05)
    h1 = write_reviews_csv(rows, tmp_path / "a.csv")
    h2 = write_reviews_csv(rows, tmp_path / "b.csv")
    assert h1 == h2 and len(h1) == 64


def test_normalize_text_removes_html_emoji():
    text, fixed = normalize_text("<span>屏幕很好 😀</span>")
    assert fixed is True
    assert text == "屏幕很好"


def test_is_ad():
    assert is_ad("加微信领内部优惠券")
    assert not is_ad("屏幕显示很细腻")


def test_detect_aspect():
    assert detect_aspect("屏幕显示很细腻") == "屏幕"
    assert detect_aspect("续航太拉胯半天就没电") == "续航"
    assert detect_aspect("买来日常使用") == "其他"


def test_split_clauses_and_gold_map():
    rows, golds = generate_reviews(50, seed=9, noise_rate=0.0)
    clean, report = clean_reviews(rows, golds)
    assert report.ad_filtered == 0
    assert report.empty_filtered == 0
    assert report.dup_filtered == 0
    assert report.invalid_rating_filtered == 0
    assert report.clean_count == 50
    gold_map = {g.clause_id: g.polarity for g in golds}
    clauses = split_clauses(clean[0]["review_id"], clean[0]["content"])
    assert len(clauses) >= 1
    assert all(c.clause_id in gold_map for c in clauses)


def test_clean_reviews_filters_all_noise():
    rows, golds = generate_reviews(500, seed=11, noise_rate=0.10)
    clean, report = clean_reviews(rows, golds)
    for r in clean:
        assert 1 <= r["rating"] <= 5
        assert len(r["content"]) >= 5
        assert not is_ad(r["content"])
        assert "<span>" not in r["content"]
    ids = [r["content"] for r in clean]
    assert len(ids) == len(set(ids))
    assert report.ad_filtered > 0 and report.empty_filtered > 0
    assert report.dup_filtered > 0 and report.invalid_rating_filtered > 0


def test_tokenize_for_lda_extracts_domain_terms():
    toks = tokenize_for_lda("说实话屏幕显示很细腻，续航很顶")
    assert "屏幕" in toks
    assert "续航" in toks
    assert "说实话" not in " ".join(toks)


def test_missing_csv_columns_raises(tmp_path):
    p = tmp_path / "bad.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "content"])
        w.writerow(["R1", "屏幕很好"])
    from jd_aspect_sentiment.data.synthetic import read_reviews_csv
    with pytest.raises(DataValidationError, match="rating"):
        list(read_reviews_csv(p))


def test_all_noise_raises():
    rows = [
        {"review_id": f"R{i}", "rating": 0, "content": ""}
        for i in range(10)
    ]
    with pytest.raises(DataValidationError):
        clean_reviews(rows)
