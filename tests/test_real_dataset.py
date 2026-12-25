"""真实京东评论 CSV 导入与弱监督标注测试（使用临时样例，不依赖本机绝对路径）。"""

from __future__ import annotations

import csv

from jd_aspect_sentiment.data.preprocess import build_clauses, clean_reviews
from jd_aspect_sentiment.data.real_dataset import (
    is_jd_raw_csv,
    read_jd_csv,
    review_gold_polarity,
    weak_label_clauses,
)

SAMPLE_ROWS = [
    {
        "id": "1001", "nickname": "张***三", "score": "5",
        "content": "屏幕显示很清晰，拍照效果不错，手感也很好，发货速度快。",
        "productColor": "黑色", "productModel": "小米",
        "creationTime": "2024/4/1 12:00", "imageCount": "2", "comment_type": "好评",
    },
    {
        "id": "1002", "nickname": "李***四", "score": "1",
        "content": "手机发热严重，玩游戏卡顿，客服态度很差劲，非常失望。",
        "productColor": "白色", "productModel": "荣耀",
        "creationTime": "2024/4/2 13:00", "imageCount": "0", "comment_type": "差评",
    },
    {
        "id": "1003", "nickname": "王***五", "score": "5",
        "content": "此用户未及时填写评价内容",
        "productColor": "黑色", "productModel": "华为",
        "creationTime": "2024/4/3 14:00", "imageCount": "0", "comment_type": "好评",
    },
]


def _write_sample(tmp_path, encoding="gb18030"):
    p = tmp_path / "jd.csv"
    with p.open("w", encoding=encoding, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(SAMPLE_ROWS[0]))
        w.writeheader()
        w.writerows(SAMPLE_ROWS)
    return p


def test_jd_csv_detection_and_import(tmp_path):
    p = _write_sample(tmp_path)
    assert is_jd_raw_csv(p)
    reviews, meta = read_jd_csv(p)
    assert len(reviews) == 2  # 默认模板被过滤
    assert meta["template_filtered"] == 1
    assert meta["brands"] == ["小米", "荣耀"]
    assert all("nickname" not in r and r["user_hash"] == "" for r in reviews)
    assert reviews[0]["review_id"] == "R1001"
    assert reviews[0]["rating"] == 5


def test_weak_labels_align_with_clauses(tmp_path):
    p = _write_sample(tmp_path, encoding="utf-8-sig")
    raw, _ = read_jd_csv(p)
    clean, quality = clean_reviews(raw)
    assert quality.clean_count == 2
    golds = weak_label_clauses(clean)
    clauses = build_clauses(clean, {g.clause_id: g.polarity for g in golds})
    assert len(golds) == len(clauses)
    assert all(c.gold_polarity in ("positive", "neutral", "negative") for c in clauses)
    neg = [c.text for c in clauses if c.gold_polarity == "negative"]
    assert any("发热" in t or "卡顿" in t or "差劲" in t for t in neg)


def test_review_gold_polarity():
    assert review_gold_polarity(1) == "negative"
    assert review_gold_polarity(2) == "negative"
    assert review_gold_polarity(3) == "neutral"
    assert review_gold_polarity(4) == "positive"
    assert review_gold_polarity(5) == "positive"
