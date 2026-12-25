"""真实京东手机评论 CSV 导入与弱监督分句标注。

合规约束：仅读取 id / score / content / productModel / productColor /
creationTime / imageCount / comment_type，主动丢弃 nickname 等身份字段。
真实数据没有分句级人工标注，分句极性由「情感词典 + 整评评分先验」生成
弱监督银标准（weak label）；评论级评测仍以真实 score 映射为金标准。
"""

from __future__ import annotations

import csv
from pathlib import Path

from ..errors import DataValidationError
from .preprocess import split_clauses
from .synthetic import GoldClause

JD_COLUMNS = {"id", "nickname", "score", "content", "comment_type"}
DEFAULT_REVIEW_MARKERS = ("此用户未", "及时填写评价内容", "默认评价", "评价内容")

POSITIVE_WORDS = (
    "不错", "很好", "非常好", "挺好", "满意", "喜欢", "清晰", "流畅", "快", "舒服",
    "漂亮", "好看", "划算", "值", "推荐", "惊艳", "给力", "顺滑", "稳定", "耐用",
    "精致", "细腻", "优秀", "棒", "赞", "完美", "省心", "放心", "惊喜", "物美价廉",
    "高性价比", "质感", "舒服", "够用", "够快", "很顶", "很香", "喜欢", "好评",
    "精美", "高级", "灵敏", "清楚", "强大", "扎实", "贴心", "贴心", "好",
)
NEGATIVE_WORDS = (
    "差", "烂", "慢", "卡", "烫", "发热", "发烫", "不行", "不好", "失望", "糟",
    "垃圾", "贵", "坑", "问题", "故障", "坏", "模糊", "暗", "吵", "假", "烦",
    "拉胯", "后悔", "退货", "投诉", "不值", "不够", "偏低", "严重", "糊", "断",
    "闪", "吐槽", "缺陷", "缺点", "毛病", "客服不", "没人", "不解决", "推诿",
    "不符", "夸大", "背刺", "割手", "硌手", "掉电", "耗电", "跳变", "断流",
)
NEGATION_WORDS = ("不", "没", "无", "别")

# 强情感词：用于在高评分好评/低评分差评中识别「真实吐槽」或「真实表扬」
STRONG_NEGATIVE_WORDS = (
    "投诉", "退货", "垃圾", "很差", "差劲", "严重", "失望", "坏", "不解决",
    "发烫", "发热", "卡顿", "故障", "后悔", "坑", "敷衍", "推诿", "背刺",
)


def detect_encoding(path: Path) -> str:
    raw = path.read_bytes()[:65536]
    # 去掉末尾若干字节，避免截断多字节字符导致严格解码误判
    probe = raw[:-8] if len(raw) > 8 else raw
    for enc in ("utf-8-sig", "gb18030", "gbk"):
        try:
            probe.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "gb18030"


def is_jd_raw_csv(path: Path) -> bool:
    enc = detect_encoding(path)
    with path.open(encoding=enc, newline="") as f:
        header = set(next(csv.reader(f), []))
    return JD_COLUMNS.issubset(header)


def read_jd_csv(path: Path, max_reviews: int | None = None) -> tuple[list[dict], dict]:
    """读取京东真实评论 CSV 并映射为项目标准评论结构。"""
    enc = detect_encoding(path)
    reviews: list[dict] = []
    template_filtered = 0
    with path.open(encoding=enc, newline="") as f:
        for row in csv.DictReader(f):
            content = (row.get("content") or "").strip()
            if any(m in content for m in DEFAULT_REVIEW_MARKERS):
                template_filtered += 1
                continue
            try:
                rating = int(row.get("score", 0))
            except (TypeError, ValueError):
                rating = 0
            reviews.append({
                "review_id": f"R{row.get('id', len(reviews) + 1)}",
                "sku_id": "",
                "model": (row.get("productModel") or "").strip(),
                "user_hash": "",  # 合规：主动丢弃 nickname
                "rating": rating,
                "review_time": (row.get("creationTime") or "").strip(),
                "content": content,
                "helpful_votes": (row.get("imageCount") or "").strip(),
                "product_color": (row.get("productColor") or "").strip(),
                "comment_type": (row.get("comment_type") or "").strip(),
            })
            if max_reviews and len(reviews) >= max_reviews:
                break
    if not reviews:
        raise DataValidationError(f"真实 CSV 中无有效评论：{path}")
    meta = {
        "encoding": enc,
        "template_filtered": template_filtered,
        "brands": sorted({r["model"] for r in reviews if r["model"]}),
        "date_range": [
            min((r["review_time"] for r in reviews if r["review_time"]), default=""),
            max((r["review_time"] for r in reviews if r["review_time"]), default=""),
        ],
        "label_policy": "评论级金标准=score映射；分句级=情感词典+评分先验弱监督银标准",
    }
    return reviews, meta


def _score_prior(rating: int) -> str:
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return "neutral"


def weak_label_clauses(reviews: list[dict]) -> list[GoldClause]:
    """为清洗后的真实评论生成弱监督分句极性（银标准）。"""
    out: list[GoldClause] = []
    for r in reviews:
        rating = int(r.get("rating", 0))
        prior = _score_prior(rating)
        for c in split_clauses(str(r["review_id"]), r["content"]):
            text = c.text
            pos = sum(1 for w in POSITIVE_WORDS if w in text)
            neg = sum(1 for w in NEGATIVE_WORDS if w in text)
            strong_neg = sum(1 for w in STRONG_NEGATIVE_WORDS if w in text)
            if neg > pos:
                pol = "negative"
            elif pos > neg:
                pol = "positive"
            elif strong_neg >= 1 and rating >= 4:
                # 好评中出现强负向词但正负词数相等时，保留该真实吐槽为负向
                pol = "negative"
            else:
                pol = prior
            out.append(GoldClause(
                review_id=c.review_id,
                clause_id=c.clause_id,
                aspect=c.aspect,
                polarity=pol,
                text=text,
            ))
    return out


def review_gold_polarity(rating: int) -> str:
    """真实评论级金标准：1-2 星负向，3 星中性，4-5 星正向。"""
    return _score_prior(rating)
