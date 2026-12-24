"""运行配置与命令行参数解析。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    seed: int = 20261012
    n_reviews: int = 30000
    noise_rate: float = 0.08
    topics: int = 8
    lda_iters: int = 25
    lda_docs: int = 2500
    alpha: float = 0.1
    beta: float = 0.01
    epochs: int = 8
    batch_size: int = 64
    lr: float = 0.001
    weight_decay: float = 0.0001
    d_model: int = 64
    heads: int = 4
    layers: int = 2
    max_len: int = 24
    test_size: float = 0.2
    train_clauses: int = 8000
    top_pain: int = 5
    input_csv: Optional[str] = None
    output_dir: Path = field(default_factory=lambda: ROOT / "data" / "processed")
    report_dir: Path = field(default_factory=lambda: ROOT / "reports")

    def validate(self) -> None:
        if self.n_reviews < 100:
            raise ConfigError("n_reviews 至少为 100")
        if not 0 <= self.noise_rate < 0.4:
            raise ConfigError("noise_rate 必须在 [0, 0.4) 范围内")
        if self.topics < 2 or self.topics > 20:
            raise ConfigError("topics 必须在 [2, 20] 范围内")
        if self.lda_iters < 5 or self.lda_docs < 100:
            raise ConfigError("lda_iters >= 5 且 lda_docs >= 100")
        if self.alpha <= 0 or self.beta <= 0:
            raise ConfigError("alpha 与 beta 必须为正数")
        if self.epochs < 1 or self.batch_size < 2 or self.lr <= 0:
            raise ConfigError("训练参数不合法")
        if self.d_model % self.heads != 0:
            raise ConfigError("d_model 必须能被 heads 整除")
        if not 0 < self.test_size < 0.5:
            raise ConfigError("test_size 必须在 (0, 0.5) 范围内")
        if self.train_clauses < 200:
            raise ConfigError("train_clauses 至少为 200")


def load_config(argv: Optional[list[str]] = None) -> Config:
    parser = argparse.ArgumentParser(
        prog="python -m jd_aspect_sentiment",
        description="基于 LDA 与 BERT 的电商评论细粒度情感分析",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="执行端到端分析与评测")
    defaults = Config()
    run.add_argument("--seed", type=int, default=defaults.seed)
    run.add_argument("--n-reviews", type=int, default=defaults.n_reviews)
    run.add_argument("--noise-rate", type=float, default=defaults.noise_rate)
    run.add_argument("--topics", type=int, default=defaults.topics)
    run.add_argument("--lda-iters", type=int, default=defaults.lda_iters)
    run.add_argument("--lda-docs", type=int, default=defaults.lda_docs)
    run.add_argument("--alpha", type=float, default=defaults.alpha)
    run.add_argument("--beta", type=float, default=defaults.beta)
    run.add_argument("--epochs", type=int, default=defaults.epochs)
    run.add_argument("--batch-size", type=int, default=defaults.batch_size)
    run.add_argument("--lr", type=float, default=defaults.lr)
    run.add_argument("--d-model", type=int, default=defaults.d_model)
    run.add_argument("--heads", type=int, default=defaults.heads)
    run.add_argument("--layers", type=int, default=defaults.layers)
    run.add_argument("--max-len", type=int, default=defaults.max_len)
    run.add_argument("--test-size", type=float, default=defaults.test_size)
    run.add_argument("--train-clauses", type=int, default=defaults.train_clauses)
    run.add_argument("--top-pain", type=int, default=defaults.top_pain)
    run.add_argument("--input-csv", type=str, default=None)
    run.add_argument("--output-dir", type=str, default=str(defaults.output_dir))
    run.add_argument("--report-dir", type=str, default=str(defaults.report_dir))
    args = parser.parse_args(argv)
    cfg = Config(
        seed=args.seed,
        n_reviews=args.n_reviews,
        noise_rate=args.noise_rate,
        topics=args.topics,
        lda_iters=args.lda_iters,
        lda_docs=args.lda_docs,
        alpha=args.alpha,
        beta=args.beta,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_model=args.d_model,
        heads=args.heads,
        layers=args.layers,
        max_len=args.max_len,
        test_size=args.test_size,
        train_clauses=args.train_clauses,
        top_pain=args.top_pain,
        input_csv=args.input_csv,
        output_dir=Path(args.output_dir),
        report_dir=Path(args.report_dir),
    )
    cfg.validate()
    return cfg
