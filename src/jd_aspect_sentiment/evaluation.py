"""分类评测指标与报告落盘。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .data.lexicon import POLARITIES


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    n = len(y_true)
    if n == 0:
        raise ValueError("评测样本为空")
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    per_class = {}
    cm = {a: {b: 0 for b in POLARITIES} for a in POLARITIES}
    for a, b in zip(y_true, y_pred):
        cm[a][b] += 1
    f1s = []
    for p in POLARITIES:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == p and b == p)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != p and b == p)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == p and b != p)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[p] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for a in y_true if a == p),
        }
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "pred_distribution": dict(Counter(y_pred)),
    }


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
