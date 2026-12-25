# 基于 LDA 与 BERT 的电商评论细粒度情感分析 —— 以京东手机评论为例

江西水利电力大学《大数据综合实训》项目。完全离线、固定种子、可运行可复核。

## 1. 环境依赖

- Python 3.13
- `numpy>=2.0,<3.0`、`pytest>=8.0,<10.0`

```bash
python -m pip install -r requirements.txt
```

## 2. 一键运行

```bash
# Windows Git Bash / Linux / macOS
PYTHONPATH=src python -m jd_aspect_sentiment run
```

默认参数：生成 30,000 条固定种子合成脱敏评论（seed=20261012，噪声率 8%），LDA K=8、Gibbs 25 轮、主题一致性 UCI Coherence；BERT 式双向 Transformer 编码器（2 层 / 4 头 / d_model=64）8 轮训练；与 TF-IDF+逻辑回归、多数类基线对比。

常用改条件参数（答辩现场可用）：

```bash
PYTHONPATH=src python -m jd_aspect_sentiment run --seed 20261013 --n-reviews 5000 --topics 6 --lda-iters 20 --epochs 6
```

导入真实京东手机评论 CSV（自动识别 GBK/UTF-8，主动丢弃 `nickname` 身份字段，过滤「此用户未及时填写评价内容」默认模板；支持标准 `review_id,rating,content` 格式或京东原始 `id,score,content,...` 格式）：

```bash
PYTHONPATH=src python -m jd_aspect_sentiment run --input-csv "C:/Users/李宇/Downloads/data.csv"
```

真实数据含 69,761 条评论（2021-10 至 2024-04，荣耀/华为/红米/小米四品牌）。因真实数据无分句级人工标注，分句极性采用「语义词典 + 整评评分先验」的**弱监督银标准**；评论级评测以真实 `score` 映射为**金标准**（1-2 星负向、3 星中性、4-5 星正向），并针对 97.8% 好评的类别不平衡引入 `class_weight=True` 评论级分类器。两套结果分别保存在 `reports/`（真实数据）与 `reports/synthetic_baseline/`（合成数据对照）。

## 3. 测试与离线验证

```bash
PYTHONPATH=src python -m pytest -q
bash scripts/offline_verify.sh
```

## 4. 输出产物

| 路径 | 内容 |
|---|---|
| `data/processed/reviews_raw.csv` | 含噪声的合成原始评论 |
| `data/processed/reviews_clean.csv` | 清洗后评论 |
| `data/processed/sentiment_pred.csv` | 分句级维度与情感预测明细 |
| `reports/quality_report.json` | 清洗规则逐项统计 |
| `reports/lda_topics.json` | 主题关键词、UCI Coherence、主题—维度映射 |
| `reports/aspect_distribution.csv` | 各维度正负中分布与痛点得分 |
| `reports/pain_points.md` | 痛点 TOP-N 与产品优化建议 |
| `reports/aspect_analysis.json` | 主题情感分布与建议结构化结果 |
| `reports/evaluation.json` | 完整指标、耗时、内存、SHA256、守恒校验 |

## 5. 设计文档与过程证据

- `docs/总体设计文档.md`
- `docs/详细设计文档.md`
- `docs/01-立项与需求定义.md`
- `docs/02-AI协作方案与决策记录.md`
- `docs/03-里程碑与进度记录.md`
- `evidence/E1-E6证据索引.md`
- `evidence/AI交互与决策摘录.md`
- `evidence/candidate_patches/`（供学生本人独立完成一项关键改动）

## 6. 数据与方法边界

项目提供两条可复现数据路径：① 默认固定种子**合成脱敏**评论（用于离线回归与 CI，不含真实个人信息）；② 用户提供的**真实京东手机评论 CSV**（仅使用文本、评分与商品型号，丢弃昵称等身份字段）。真实数据分句级标签为弱监督银标准，不冒充人工标注；评论级指标以真实评分金标准为准。本实现采用 BERT 架构的轻量化从零训练版本，不使用预训练权重；如需切换 `bert-base-chinese`，需另行联网下载权重并注明来源。

## 7. GitHub 与 CI

远程仓库：**https://github.com/uuu841/-**（公开）。PR #1 `https://github.com/uuu841/-/pull/1` 已合并，GitHub Actions 多次运行全部 success。

由于本机代理拦截 github.com 的 Git smart HTTP，但 `api.github.com` 可访问，提供 `scripts/push_via_api.py` 通过官方 REST API 完整还原提交历史：

```bash
GH_TOKEN=<token> python scripts/push_via_api.py uuu841/- main
```

CI 配置见 `.github/workflows/ci.yml`，自动执行测试、离线端到端复现与指标断言。
