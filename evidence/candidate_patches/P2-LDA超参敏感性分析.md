# P2：LDA 主题数与 Dirichlet 先验的超参敏感性改造

## 1. 改动位置

`src/jd_aspect_sentiment/config.py`、`src/jd_aspect_sentiment/models/lda.py`

## 2. 候选改动说明

1. 在 `config.py` 中增加 `--alpha` 与 `--topics` 的联动校验：当 `topics > 10` 且 `alpha > 0.2` 时提示"主题粒度偏细且先验偏平滑，可能导致主题混杂"；
2. 在 `models/lda.py` 的 `summary()` 中新增 `topic_entropy`：计算每个主题词分布 φ 的信息熵，用于量化主题聚焦程度；
3. 固定 seed，分别在 `topics=6, 8, 10` 与 `alpha=0.05, 0.1, 0.2` 下运行，记录 UCI Coherence 与维度映射覆盖率。

## 3. 验证命令

```bash
PYTHONPATH=src python -m pytest -q
for K in 6 8 10; do
  PYTHONPATH=src python -m jd_aspect_sentiment run --n-reviews 3000 --topics $K --lda-iters 20 --lda-docs 1200 --epochs 4 --train-clauses 2000 \
    --report-dir reports/sens_K$K
done
```

## 4. 预期现象

- 主题熵随 α 增大而升高（分布更平滑）；
- UCI Coherence 在某一 K 出现峰值，而非单调变化；
- 全部测试通过，分布守恒仍为 True。

## 5. 本人解释（请手写填写）

- 为什么 LDA 的主题数不是越大越好？
- α 与 β 分别控制什么先验？为什么本实验固定 β 只调 α？
- 根据实测表格，你会为本项目选择哪组超参，理由是什么？

```text
【待本人填写】
```
