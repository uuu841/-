"""评论清洗、质量校验、分句与维度槽位标注。"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass, field
from typing import Iterable

from .lexicon import AD_TEMPLATES, KEYWORD_TO_ASPECT
from .synthetic import GoldClause

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
SPLIT_RE = re.compile(r"[，。；！？,.!?]+")


@dataclass
class Clause:
    review_id: str
    clause_id: str
    text: str
    aspect: str
    gold_polarity: str = ""


@dataclass
class QualityReport:
    raw_count: int = 0
    html_fixed: int = 0
    ad_filtered: int = 0
    empty_filtered: int = 0
    dup_filtered: int = 0
    invalid_rating_filtered: int = 0
    clean_count: int = 0
    clause_count: int = 0
    aspect_coverage: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["retention_rate"] = round(self.clean_count / max(1, self.raw_count), 4)
        return d


def normalize_text(text: str) -> tuple[str, bool]:
    """去除 HTML、URL、表情与控制字符，返回 (文本, 是否发生修复)。"""
    if text is None:
        return "", False
    s = html.unescape(str(text))
    s2 = HTML_TAG_RE.sub("", s)
    s2 = URL_RE.sub("", s2)
    s2 = EMOJI_RE.sub("", s2)
    s2 = CONTROL_RE.sub("", s2)
    s2 = re.sub(r"\s+", " ", s2).strip()
    return s2, s2 != s


def is_ad(text: str) -> bool:
    return any(ad in text for ad in AD_TEMPLATES)


def detect_aspect(text: str) -> str:
    """按关键词最长匹配分句维度，未命中返回 '其他'。"""
    hits = [kw for kw in KEYWORD_TO_ASPECT if kw in text]
    if not hits:
        return "其他"
    best = max(hits, key=len)
    return KEYWORD_TO_ASPECT[best]


def split_clauses(review_id: str, content: str) -> list[Clause]:
    parts = [p.strip() for p in SPLIT_RE.split(content) if p and p.strip()]
    out: list[Clause] = []
    for i, part in enumerate(parts, start=1):
        out.append(
            Clause(
                review_id=review_id,
                clause_id=f"{review_id}#C{i}",
                text=part,
                aspect=detect_aspect(part),
            )
        )
    return out


def clean_reviews(
    reviews: Iterable[dict], gold_clauses: Iterable[GoldClause] | None = None
) -> tuple[list[dict], QualityReport]:
    """按设计文档 2.2 的顺序清洗并返回 (清洗后评论, 质量报告)。"""
    from ..errors import DataValidationError

    gold_map: dict[str, str] = {}
    if gold_clauses:
        for gc in gold_clauses:
            gold_map[gc.clause_id] = gc.polarity

    report = QualityReport()
    seen_hashes: set[str] = set()
    clean: list[dict] = []

    for raw in reviews:
        report.raw_count += 1
        content, fixed = normalize_text(raw.get("content", ""))
        if fixed:
            report.html_fixed += 1
        if is_ad(content):
            report.ad_filtered += 1
            continue
        if len(content) < 5:
            report.empty_filtered += 1
            continue
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            report.dup_filtered += 1
            continue
        try:
            rating = int(raw.get("rating", 0))
        except (TypeError, ValueError):
            report.invalid_rating_filtered += 1
            continue
        if rating < 1 or rating > 5:
            report.invalid_rating_filtered += 1
            continue
        seen_hashes.add(digest)
        item = dict(raw)
        item["content"] = content
        item["rating"] = rating
        clean.append(item)

    if not clean:
        raise DataValidationError("清洗后无有效评论，请检查输入数据与噪声率")

    report.clean_count = len(clean)
    clauses = build_clauses(clean, gold_map)
    report.clause_count = len(clauses)
    cov: dict[str, int] = {}
    for c in clauses:
        cov[c.aspect] = cov.get(c.aspect, 0) + 1
    report.aspect_coverage = dict(sorted(cov.items(), key=lambda kv: -kv[1]))
    return clean, report


def build_clauses(reviews: list[dict], gold_map: dict[str, str] | None = None) -> list[Clause]:
    gold_map = gold_map or {}
    out: list[Clause] = []
    for r in reviews:
        for c in split_clauses(str(r["review_id"]), r["content"]):
            if c.clause_id in gold_map:
                c.gold_polarity = gold_map[c.clause_id]
            out.append(c)
    return out


def tokenize_for_lda(text: str) -> list[str]:
    """领域词项切分：先剥离通用套话，再抽取维度关键词与字符 bigram。"""
    from .lexicon import GENERAL_CLAUSES, KEYWORD_TO_ASPECT, PREFIXES

    s = str(text)
    for phrase in sorted(set(PREFIXES) | set(GENERAL_CLAUSES), key=len, reverse=True):
        if phrase:
            s = s.replace(phrase, " ")
    tokens = [kw for kw in KEYWORD_TO_ASPECT if kw in s]
    chars = [ch for ch in s if ch not in "，。；！？、：\"'（）()[]【】 \t\n\r,.!?~·|-_/"]
    chars = [
        ch for ch in chars
        if ch not in "的了是很挺也就都和在有不我买用个这那吧啊还太点些会能把被让给对说起来去要真凑合"
    ]
    tokens.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return tokens
