"""固定种子合成脱敏京东手机评论语料生成器。"""

from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

from .lexicon import (
    AD_TEMPLATES,
    ALL_ASPECT_NAMES,
    ASPECT_BY_NAME,
    CONNECTORS,
    GENERAL_CLAUSES,
    PREFIXES,
    POLARITIES,
)

MODELS = (
    ("SKU-001", "星河 X1 Pro"),
    ("SKU-002", "星河 X1"),
    ("SKU-003", "云帆 S3"),
    ("SKU-004", "极光 Note 5"),
    ("SKU-005", "青禾 A2"),
)

RATING_WEIGHTS = (0.08, 0.10, 0.14, 0.30, 0.38)  # 1..5 星
POLARITY_BY_RATING = {
    1: (0.85, 0.10, 0.05),  # negative, neutral, positive
    2: (0.78, 0.14, 0.08),
    3: (0.20, 0.60, 0.20),
    4: (0.05, 0.12, 0.83),
    5: (0.03, 0.09, 0.88),
}


@dataclass
class GoldClause:
    review_id: str
    clause_id: str
    aspect: str
    polarity: str
    text: str


def _weighted_polarity(rng: random.Random, rating: int) -> str:
    weights = POLARITY_BY_RATING[rating]
    return rng.choices(POLARITIES, weights=weights, k=1)[0]


def _user_hash(rng: random.Random) -> str:
    return "U" + hashlib.sha256(str(rng.getrandbits(64)).encode()).hexdigest()[:12]


def _make_clause(rng: random.Random, aspect: str, polarity: str) -> str:
    return rng.choice(ASPECT_BY_NAME[aspect].phrases[polarity])


def _generate_clean_review(rng: random.Random, idx: int) -> tuple[dict, list[GoldClause]]:
    rating = rng.choices([1, 2, 3, 4, 5], weights=RATING_WEIGHTS, k=1)[0]
    sku, model = rng.choice(MODELS)
    n_aspects = rng.choices([1, 2, 3], weights=[0.45, 0.40, 0.15], k=1)[0]
    aspects = rng.sample(list(ALL_ASPECT_NAMES), n_aspects)

    pieces: list[str] = []
    clauses: list[GoldClause] = []
    review_id = f"R{idx:06d}"
    prefix = rng.choice(PREFIXES)

    for j, aspect in enumerate(aspects):
        # 约 20% 的评论出现混合情感，体现细粒度分析的必要性
        polarity = _weighted_polarity(rng, rating)
        if rng.random() < 0.20:
            polarity = rng.choice(POLARITIES)
        text = _make_clause(rng, aspect, polarity)
        if j == 0 and prefix:
            text = prefix + text
        if j > 0:
            pieces.append(rng.choice(CONNECTORS))
        pieces.append(text)
        clauses.append(
            GoldClause(
                review_id=review_id,
                clause_id=f"{review_id}#C{j + 1}",
                aspect=aspect,
                polarity=polarity,
                text=text,
            )
        )

    if rng.random() < 0.25:
        general = rng.choice(GENERAL_CLAUSES)
        pieces.append("。" + general)
        clauses.append(
            GoldClause(
                review_id=review_id,
                clause_id=f"{review_id}#C{len(clauses) + 1}",
                aspect="其他",
                polarity="neutral" if rating == 3 else ("positive" if rating >= 4 else "negative"),
                text=general,
            )
        )

    review = {
        "review_id": review_id,
        "sku_id": sku,
        "model": model,
        "user_hash": _user_hash(rng),
        "rating": rating,
        "review_time": (date(2026, 1, 1) + timedelta(days=rng.randint(0, 280))).isoformat(),
        "content": "".join(pieces),
        "helpful_votes": rng.randint(0, 60),
    }
    return review, clauses


def _inject_noise(rows: list[dict], rng: random.Random, noise_rate: float) -> list[dict]:
    """注入空文本、重复、非法评分、HTML/表情、广告水贴，供清洗规则检出。"""
    noisy = [dict(r) for r in rows]
    n = len(noisy)
    each = max(1, int(n * noise_rate / 5))
    if noise_rate <= 0:
        return noisy

    # 重复评论
    for i in range(each):
        src = dict(rng.choice(noisy[:n]))
        src["review_id"] = f"RDUP{i:06d}"
        noisy.append(src)

    # 空文本 / 过短
    for i in range(each):
        src = dict(rng.choice(noisy[:n]))
        src["review_id"] = f"REMPTY{i:06d}"
        src["content"] = rng.choice(["", "   ", "好"])
        noisy.append(src)

    # 非法评分
    for i in range(each):
        src = dict(rng.choice(noisy[:n]))
        src["review_id"] = f"RRATE{i:06d}"
        src["rating"] = rng.choice([0, 6, -1])
        noisy.append(src)

    # HTML / 表情噪声
    for i in range(each):
        src = dict(rng.choice(noisy[:n]))
        src["review_id"] = f"RHTML{i:06d}"
        src["content"] = "<span>" + src["content"] + "</span> 😀👍"
        noisy.append(src)

    # 广告水贴
    for i in range(each):
        src = dict(rng.choice(noisy[:n]))
        src["review_id"] = f"RAD{i:06d}"
        src["content"] = rng.choice(AD_TEMPLATES) + "，" + rng.choice(AD_TEMPLATES)
        noisy.append(src)

    rng.shuffle(noisy)
    return noisy


def generate_reviews(
    n_reviews: int, seed: int, noise_rate: float = 0.08
) -> tuple[list[dict], list[GoldClause]]:
    """生成评论与对应分句真值标签。"""
    rng = random.Random(seed)
    clean: list[dict] = []
    golds: list[GoldClause] = []
    seen: set[str] = set()
    for i in range(n_reviews):
        for _ in range(30):
            review, clauses = _generate_clean_review(rng, i + 1)
            if review["content"] not in seen:
                break
        seen.add(review["content"])
        clean.append(review)
        golds.extend(clauses)
    return _inject_noise(clean, rng, noise_rate), golds


def write_reviews_csv(reviews: list[dict], path: Path) -> str:
    """写出评论 CSV 并返回内容 SHA256。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "review_id", "sku_id", "model", "user_hash", "rating",
        "review_time", "content", "helpful_votes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reviews)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reviews_csv(path: Path) -> Iterator[dict]:
    """读取评论 CSV（UTF-8 / UTF-8-SIG）。"""
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"review_id", "rating", "content"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            from ..errors import DataValidationError
            raise DataValidationError(f"输入 CSV 缺少必需列: {sorted(missing)}")
        yield from reader
