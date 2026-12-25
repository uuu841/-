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


def test_pain_points_note_matches_data_source(tmp_path):
    """真实数据模式不得沿用合成语料的方法说明（防止报告口径失真）。"""
    from jd_aspect_sentiment.analysis.aspect import save_pain_points_markdown

    recs = [{
        "rank": 1, "aspect": "屏幕", "mentions": 10, "negative_ratio": 0.2,
        "pain_score": 0.5, "top_negative_phrases": [], "advice": "建议继续优化。",
    }]
    lda_summary = {"topics": [], "uci_coherence": 0.4}
    for source, expected, forbidden in (
        ("jd_real_csv:data.csv", "真实京东手机评论脱敏数据集", "合成脱敏"),
        ("synthetic:seed=1", "合成脱敏京东手机评论语料", "真实京东手机评论脱敏数据集"),
    ):
        p = tmp_path / f"pain_{source.split(':')[0]}.md"
        save_pain_points_markdown(recs, lda_summary, p, data_source=source)
        text = p.read_text(encoding="utf-8")
        assert expected in text and forbidden not in text
