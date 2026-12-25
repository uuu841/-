"""主题—维度映射、细粒度情感聚合、痛点与优化建议。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..data.lexicon import ASPECT_BY_NAME, ASPECTS, POLARITIES
from ..data.preprocess import Clause
from ..models.lda import LDAModel


def aggregate_aspects(clauses: list[Clause]) -> dict:
    """按维度汇总情感分布并计算痛点得分，保证分布守恒。"""
    by_aspect: dict[str, Counter[str]] = defaultdict(Counter)
    neg_phrases: dict[str, Counter[str]] = defaultdict(Counter)
    for c in clauses:
        pol = c.pred_polarity or c.gold_polarity
        if pol not in POLARITIES:
            continue
        by_aspect[c.aspect][pol] += 1
        if pol == "negative":
            neg_phrases[c.aspect][c.text] += 1

    distribution = {}
    for aspect, counts in by_aspect.items():
        total = sum(counts.values())
        ratios = {p: round(counts[p] / total, 4) for p in POLARITIES}
        distribution[aspect] = {
            "total": total,
            "counts": {p: counts[p] for p in POLARITIES},
            "ratios": ratios,
            "pain_score": round(ratios["negative"] * math.log1p(total), 4),
            "top_negative_phrases": [p for p, _ in neg_phrases[aspect].most_common(3)],
        }
    ordered = dict(sorted(distribution.items(), key=lambda kv: -kv[1]["pain_score"]))
    return {
        "total_clauses": sum(v["total"] for v in ordered.values()),
        "by_aspect": ordered,
    }


def topic_sentiment(
    clauses: list[Clause], lda: LDAModel, review_texts: dict[str, str]
) -> dict:
    """按 LDA 主题与映射维度汇总情感分布。"""
    buckets: dict[int, Counter[str]] = defaultdict(Counter)
    for c in clauses:
        pol = c.pred_polarity or c.gold_polarity
        if pol not in POLARITIES:
            continue
        text = review_texts.get(c.review_id, c.text)
        k = lda.dominant_topic(text)
        buckets[k][pol] += 1
    out = {}
    for k, counts in buckets.items():
        total = sum(counts.values())
        out[str(k)] = {
            "topic_id": k,
            "aspect": lda.topic_aspects[k],
            "top_words": lda.topic_words[k],
            "total": total,
            "counts": {p: counts[p] for p in POLARITIES},
            "ratios": {p: round(counts[p] / total, 4) for p in POLARITIES},
        }
    return out


def build_recommendations(agg: dict, top_n: int = 5) -> list[dict]:
    """基于痛点得分 TOP-N 生成产品优化建议。"""
    items = list(agg["by_aspect"].items())[:top_n]
    recs = []
    for rank, (aspect, stat) in enumerate(items, start=1):
        lex = ASPECT_BY_NAME.get(aspect)
        dominant = max(POLARITIES, key=lambda p: stat["ratios"][p])
        advice = lex.advice[dominant] if lex else "建议进一步收集该维度评论并人工抽检。"
        recs.append({
            "rank": rank,
            "aspect": aspect,
            "mentions": stat["total"],
            "negative_ratio": stat["ratios"]["negative"],
            "pain_score": stat["pain_score"],
            "top_negative_phrases": stat["top_negative_phrases"],
            "advice": advice,
        })
    return recs


def save_pain_points_markdown(
    recs: list[dict], lda_summary: dict, path, data_source: str = "synthetic"
) -> None:
    lines = [
        "# 京东手机评论细粒度情感分析与产品优化建议",
        "",
        "## 1. LDA 主题与产品维度映射",
        "",
        "| 主题 | 映射维度 | 匹配分 | Top-10 关键词 |",
        "|---|---|---|---|",
    ]
    for t in lda_summary["topics"]:
        lines.append(
            f"| T{t['topic_id']} | {t['aspect']} | {t['match_score']} | {' / '.join(t['top_words'])} |"
        )
    lines += [
        "",
        f"主题一致性 UCI Coherence：`{lda_summary['uci_coherence']}`",
        "",
        "## 2. 痛点 TOP-N 与优化建议",
        "",
    ]
    for r in recs:
        lines += [
            f"### {r['rank']}. {r['aspect']}（痛点得分 {r['pain_score']}，提及 {r['mentions']} 次，负向占比 {r['negative_ratio']:.2%}）",
            "",
            f"- 高频负向表述：{'；'.join(r['top_negative_phrases']) or '无'}",
            f"- 建议：{r['advice']}",
            "",
        ]
    lines += ["## 3. 数据与方法说明", ""]
    if data_source.startswith("jd_real_csv"):
        lines += [
            "本报告数据为用户提供的**真实京东手机评论脱敏数据集**（GBK/GB18030 编码，",
            "覆盖华为/荣耀/红米/小米四个品牌，2021-10 至 2024-04）。导入时主动丢弃 `nickname`",
            "身份字段、过滤「此用户未及时填写评价内容」等平台默认模板，不含个人敏感信息；",
            "评论级金标准由真实 `score` 映射（1-2 负向 / 3 中性 / 4-5 正向），",
            "分句级极性为「情感词典 + 整评评分先验」生成的弱监督**银标准**，",
            "因此分句级指标用于方法验证，真实类别不平衡下的结论以评论级类别加权评测为准。",
            "",
        ]
    else:
        lines += [
            "本报告数据为固定随机种子生成的合成脱敏京东手机评论语料，不含真实个人信息与真实平台爬取内容；",
            "结论用于方法验证与流程演示，不代表真实市场总体分布。",
            "",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
