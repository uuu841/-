"""命令行入口：python -m jd_aspect_sentiment run [options]。"""

from __future__ import annotations

import json
import sys

from .config import load_config
from .errors import ConfigError, DataValidationError
from .pipeline import run


def main(argv: list[str] | None = None) -> int:
    try:
        cfg = load_config(argv)
    except (ConfigError, SystemExit) as exc:
        if isinstance(exc, SystemExit):
            return exc.code or 0
        print(f"[配置错误] {exc}", file=sys.stderr)
        return 2
    try:
        result = run(cfg)
    except (DataValidationError, FileNotFoundError, ValueError) as exc:
        print(f"[数据错误] {exc}", file=sys.stderr)
        return 2
    summary = {
        "reviews": result["data_quality"]["clean_count"],
        "clauses": result["conservation"]["clause_total"],
        "lda_coherence": result["lda"]["uci_coherence"],
        "bert_macro_f1": result["models"]["bert_style_transformer"]["macro_f1"],
        "tfidf_macro_f1": result["models"]["tfidf_logreg_baseline"]["macro_f1"],
        "majority_macro_f1": result["models"]["majority_baseline"]["macro_f1"],
        "conservation_ok": result["conservation"]["consistent"],
        "total_sec": result["timings_sec"]["total_sec"],
        "peak_memory_mb": result["peak_memory_mb"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
