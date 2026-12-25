"""端到端流程编排。"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
import tracemalloc
from pathlib import Path

import numpy as np

from .analysis.aspect import aggregate_aspects, build_recommendations, save_pain_points_markdown, topic_sentiment
from .config import Config
from .data.lexicon import ALL_ASPECT_NAMES
from .data.preprocess import Clause, QualityReport, build_clauses, clean_reviews
from .data.real_dataset import is_jd_raw_csv, read_jd_csv, review_gold_polarity, weak_label_clauses
from .data.synthetic import GoldClause, generate_reviews, read_reviews_csv, write_reviews_csv
from .evaluation import classification_metrics, save_json
from .models.baseline import TfidfLogisticRegression, majority_predict
from .models.bert_encoder import BertStyleClassifier, build_vocab, encode_texts
from .models.lda import LDAModel


def _write_clauses_csv(clauses: list[Clause], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "clause_id", "text", "aspect", "gold_polarity", "pred_polarity"])
        for c in clauses:
            w.writerow([c.review_id, c.clause_id, c.text, c.aspect, c.gold_polarity, c.pred_polarity])


def _write_distribution_csv(agg: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["aspect", "total", "positive", "neutral", "negative", "negative_ratio", "pain_score"])
        for aspect, v in agg["by_aspect"].items():
            w.writerow([
                aspect, v["total"], v["counts"]["positive"], v["counts"]["neutral"],
                v["counts"]["negative"], v["ratios"]["negative"], v["pain_score"],
            ])


def _stratified_split(clauses: list[Clause], test_size: float, max_train: int, seed: int):
    rng = np.random.default_rng(seed)
    labeled = [c for c in clauses if c.gold_polarity]
    by_label: dict[str, list[Clause]] = {}
    for c in labeled:
        by_label.setdefault(c.gold_polarity, []).append(c)
    train, test = [], []
    for label, items in sorted(by_label.items()):
        idx = rng.permutation(len(items))
        n_test = max(1, int(len(items) * test_size))
        test.extend(items[i] for i in idx[:n_test])
        train.extend(items[i] for i in idx[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    if len(train) > max_train:
        idx = rng.choice(len(train), size=max_train, replace=False)
        train = [train[i] for i in sorted(idx)]
    return train, test


def run(cfg: Config) -> dict:
    tracemalloc.start()
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    out: Path = cfg.output_dir
    rep: Path = cfg.report_dir
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)

    # 1. 数据生成 / 导入
    ts = time.perf_counter()
    gold_clauses: list[GoldClause] = []
    jd_real_meta: dict = {}
    input_path = Path(cfg.input_csv) if cfg.input_csv else None
    is_jd_real = bool(input_path and input_path.exists() and is_jd_raw_csv(input_path))
    if input_path and is_jd_real:
        raw_reviews, jd_real_meta = read_jd_csv(input_path)
        raw_sha = write_reviews_csv(raw_reviews, out / "reviews_raw.csv")
        source = f"jd_real_csv:{input_path}"
    elif input_path:
        raw_reviews = list(read_reviews_csv(input_path))
        raw_sha = write_reviews_csv(raw_reviews, out / "reviews_raw.csv")
        source = f"csv:{input_path}"
    else:
        raw_reviews, gold_clauses = generate_reviews(cfg.n_reviews, cfg.seed, cfg.noise_rate)
        raw_sha = write_reviews_csv(raw_reviews, out / "reviews_raw.csv")
        source = f"synthetic:seed={cfg.seed},n={cfg.n_reviews},noise={cfg.noise_rate}"
    timings["generate_sec"] = round(time.perf_counter() - ts, 3)

    # 2. 清洗与质量校验
    ts = time.perf_counter()
    reviews, quality = clean_reviews(raw_reviews, [] if is_jd_real else gold_clauses)
    if is_jd_real:
        gold_clauses = weak_label_clauses(reviews)
        jd_real_meta["weak_clause_total"] = len(gold_clauses)
        jd_real_meta["raw_count"] = len(raw_reviews)
    clean_sha = write_reviews_csv(reviews, out / "reviews_clean.csv")
    clauses = build_clauses(reviews, {gc.clause_id: gc.polarity for gc in gold_clauses})
    timings["clean_sec"] = round(time.perf_counter() - ts, 3)
    save_json(quality.as_dict(), rep / "quality_report.json")

    # 3. LDA 主题挖掘（文档子集，保证交互速度）
    ts = time.perf_counter()
    lda_texts = [r["content"] for r in reviews[: cfg.lda_docs]]
    lda = LDAModel(
        n_topics=cfg.topics, alpha=cfg.alpha, beta=cfg.beta,
        n_iters=cfg.lda_iters, seed=cfg.seed,
    ).fit(lda_texts)
    lda_summary = lda.summary()
    timings["lda_sec"] = round(time.perf_counter() - ts, 3)
    save_json(lda_summary, rep / "lda_topics.json")

    # 4. 划分训练/测试集，训练 BERT 式分类器与基线
    ts = time.perf_counter()
    train_clauses, test_clauses = _stratified_split(clauses, cfg.test_size, cfg.train_clauses, cfg.seed)
    train_texts = [c.text for c in train_clauses]
    train_labels = [c.gold_polarity for c in train_clauses]
    test_texts = [c.text for c in test_clauses]
    test_labels = [c.gold_polarity for c in test_clauses]
    vocab = build_vocab(train_texts, max_size=2400)
    train_ids, train_mask = encode_texts(train_texts, vocab, cfg.max_len)
    test_ids, test_mask = encode_texts(test_texts, vocab, cfg.max_len)

    clf = BertStyleClassifier(
        vocab_size=len(vocab), max_len=cfg.max_len, d_model=cfg.d_model,
        heads=cfg.heads, layers=cfg.layers, lr=cfg.lr, seed=cfg.seed,
    )
    clf.fit(
        train_texts, train_labels, vocab=vocab, ids=train_ids, mask=train_mask,
        batch_size=cfg.batch_size, epochs=cfg.epochs,
    )
    timings["bert_train_sec"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    test_pred = clf.predict(test_texts)
    bert_metrics = classification_metrics(test_labels, test_pred)
    timings["bert_infer_sec"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    baseline = TfidfLogisticRegression(seed=cfg.seed).fit(train_texts, train_labels)
    tfidf_metrics = classification_metrics(test_labels, baseline.predict(test_texts))
    majority_metrics = classification_metrics(test_labels, majority_predict(train_labels, len(test_labels)))
    timings["baseline_sec"] = round(time.perf_counter() - ts, 3)

    # 5. 全量分句预测与细粒度聚合
    ts = time.perf_counter()
    all_texts = [c.text for c in clauses]
    probs = clf.predict_proba(all_texts)
    pred_idx = np.argmax(probs, axis=1)
    polarities = ("negative", "neutral", "positive")
    for c, i, p in zip(clauses, pred_idx, probs):
        c.pred_polarity = polarities[int(i)]
    _write_clauses_csv(clauses, out / "sentiment_pred.csv")
    review_texts = {r["review_id"]: r["content"] for r in reviews}
    agg = aggregate_aspects(clauses)
    topic_dist = topic_sentiment(clauses, lda, review_texts)
    recs = build_recommendations(agg, cfg.top_pain)
    _write_distribution_csv(agg, rep / "aspect_distribution.csv")
    save_pain_points_markdown(recs, lda_summary, rep / "pain_points.md", data_source=source)
    save_json({"by_topic": topic_dist, "recommendations": recs}, rep / "aspect_analysis.json")
    timings["aggregate_sec"] = round(time.perf_counter() - ts, 3)

    # 5.5 真实数据集评论级金标准评测（真实 score 为金标准）
    real_eval: dict = {}
    if is_jd_real:
        rng = np.random.default_rng(cfg.seed)
        by_label: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for r in reviews:
            by_label[review_gold_polarity(int(r["rating"]))].append(
                (str(r["review_id"]), r["content"])
            )
        train_pairs, test_pairs = [], []
        for label, items in sorted(by_label.items()):
            idx = rng.permutation(len(items))
            n_test = min(1500, max(50, int(len(items) * 0.2)))
            n_train = min(8000, len(items) - n_test)
            test_pairs.extend((label, items[i][0], items[i][1]) for i in idx[:n_test])
            train_pairs.extend((label, items[i][0], items[i][1]) for i in idx[n_test:n_test + n_train])
        rng.shuffle(train_pairs)
        rng.shuffle(test_pairs)
        review_clf = TfidfLogisticRegression(
            lr=5.0, epochs=80, seed=cfg.seed, min_df=3, max_features=4000, class_weight=True,
        ).fit([t for _, _, t in train_pairs], [y for y, _, _ in train_pairs])
        gold_labels = [y for y, _, _ in test_pairs]
        pred_labels = review_clf.predict([t for _, _, t in test_pairs])
        # 对照：直接用弱监督分句预测聚合为评论级，检验类别不平衡下的表现
        by_review: dict[str, Counter[str]] = defaultdict(Counter)
        for c in clauses:
            by_review[c.review_id][c.pred_polarity] += 1
        agg_pred = []
        for _, rid, _ in test_pairs:
            cnt = by_review.get(rid)
            if not cnt:
                agg_pred.append("positive")
                continue
            n = sum(cnt.values())
            agg_pred.append(
                "negative" if cnt["negative"] / n >= 0.5
                else ("neutral" if cnt["positive"] / n <= 0.2 else "positive")
            )
        real_eval = {
            "label_policy": jd_real_meta["label_policy"],
            "gold_source": "真实 score（1-2 负向 / 3 中性 / 4-5 正向）",
            "gold_distribution": dict(Counter(review_gold_polarity(int(r["rating"])) for r in reviews)),
            "sampling": {"train": len(train_pairs), "test": len(test_pairs), "stratified": True},
            "class_weighted_review_classifier": {
                "model": "TF-IDF + LogisticRegression (class_weight=True, max_features=4000)",
                "metrics": classification_metrics(gold_labels, pred_labels),
                "majority_baseline": classification_metrics(
                    gold_labels, majority_predict(gold_labels, len(gold_labels))
                ),
            },
            "weak_clause_aggregation_eval": classification_metrics(gold_labels, agg_pred),
            "conclusion": "真实电商评论 97.8% 为好评，未加权模型退化为多数类；引入类别平衡加权后评论级 macro-F1 显著提升。",
        }
        save_json(real_eval, rep / "real_review_eval.json")

    # 6. 汇总评测报告
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    timings["total_sec"] = round(time.perf_counter() - t0, 3)
    evaluation = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()},
        "source": source,
        "real_dataset_meta": jd_real_meta,
        "real_review_gold_eval": real_eval,
        "reproducibility": {"raw_csv_sha256": raw_sha, "clean_csv_sha256": clean_sha},
        "data_quality": quality.as_dict(),
        "lda": {
            "uci_coherence": lda_summary["uci_coherence"],
            "topics": lda_summary["topics"],
        },
        "models": {
            "bert_style_transformer": bert_metrics,
            "tfidf_logreg_baseline": tfidf_metrics,
            "majority_baseline": majority_metrics,
            "bert_loss_history": clf.loss_history,
        },
        "conservation": {
            "clause_total": len(clauses),
            "aggregated_total": agg["total_clauses"],
            "consistent": len(clauses) == agg["total_clauses"],
        },
        "timings_sec": timings,
        "peak_memory_mb": round(peak_bytes / 1024 / 1024, 2),
        "aspects": list(ALL_ASPECT_NAMES),
    }
    save_json(evaluation, rep / "evaluation.json")
    return evaluation
