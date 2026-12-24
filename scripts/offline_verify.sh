#!/usr/bin/env bash
# 离线一键验证：安装依赖 -> 运行测试 -> 端到端复现 -> 关键指标断言
# 不依赖外网（requirements 已缓存时可用 --no-index）与 GitHub
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -m pip install -r requirements.txt
python -m pytest -q
python -m jd_aspect_sentiment run \
  --seed 20261012 --n-reviews 30000 --topics 8 \
  --lda-iters 25 --lda-docs 2500 --epochs 8 --train-clauses 8000
python -c "
import json
d = json.load(open('reports/evaluation.json', encoding='utf-8'))
assert d['conservation']['consistent']
assert d['lda']['uci_coherence'] > 0
assert d['models']['bert_style_transformer']['macro_f1'] > d['models']['majority_baseline']['macro_f1']
print('OFFLINE VERIFY PASS')
"
