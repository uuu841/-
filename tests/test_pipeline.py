"""端到端集成、异常与回归测试。"""

import json
import subprocess
import sys

import pytest

from jd_aspect_sentiment.config import Config, load_config
from jd_aspect_sentiment.errors import ConfigError
from jd_aspect_sentiment.pipeline import run


@pytest.fixture(scope="module")
def tiny_result(tmp_path_factory):
    base = tmp_path_factory.mktemp("tiny_run")
    cfg = Config(
        seed=2026, n_reviews=800, noise_rate=0.08, topics=4,
        lda_iters=6, lda_docs=300, epochs=6, train_clauses=1000,
        max_len=24, output_dir=base / "out", report_dir=base / "rep",
    )
    return run(cfg), cfg


def test_end_to_end_outputs_and_conservation(tiny_result):
    res, cfg = tiny_result
    for name in ("reviews_raw.csv", "reviews_clean.csv", "sentiment_pred.csv"):
        assert (cfg.output_dir / name).exists()
    for name in ("quality_report.json", "lda_topics.json", "aspect_distribution.csv", "pain_points.md", "evaluation.json", "aspect_analysis.json"):
        assert (cfg.report_dir / name).exists()
    assert res["conservation"]["consistent"] is True
    assert res["data_quality"]["clean_count"] > 0
    assert res["lda"]["uci_coherence"] > 0
    assert res["models"]["bert_style_transformer"]["macro_f1"] > res["models"]["majority_baseline"]["macro_f1"]


def test_same_seed_produces_same_sha256(tiny_result, tmp_path):
    _, cfg = tiny_result
    cfg2 = Config(**{**cfg.__dict__, "output_dir": tmp_path / "out2", "report_dir": tmp_path / "rep2"})
    res2 = run(cfg2)
    assert res2["reproducibility"]["raw_csv_sha256"] == tiny_result[0]["reproducibility"]["raw_csv_sha256"]
    assert res2["reproducibility"]["clean_csv_sha256"] == tiny_result[0]["reproducibility"]["clean_csv_sha256"]


def test_config_validation():
    with pytest.raises(ConfigError):
        Config(n_reviews=10).validate()
    with pytest.raises(ConfigError):
        Config(d_model=64, heads=3).validate()
    with pytest.raises(ConfigError):
        Config(noise_rate=0.9).validate()


def test_cli_invalid_config_exit_code():
    proc = subprocess.run(
        [sys.executable, "-m", "jd_aspect_sentiment", "run", "--n-reviews", "1"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2
    assert "配置错误" in proc.stderr


def test_cli_missing_input_csv_exit_code(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "jd_aspect_sentiment", "run", "--input-csv", str(tmp_path / "nope.csv")],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2
    assert "数据错误" in proc.stderr


def test_report_json_serializable(tiny_result):
    res, cfg = tiny_result
    data = json.loads((cfg.report_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert data["conservation"]["consistent"] is True
    assert 0 <= data["models"]["bert_style_transformer"]["macro_f1"] <= 1
