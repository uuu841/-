# 会话交接文档（HANDOFF）

> 用途：用户在任意新会话中粘贴本文件，即可无上下文损失地继续推进项目。
> 最后更新：2026-12-25 ｜ 工作区：`D:/shixun` ｜ 远程仓库：`https://github.com/uuu841/-`（公开）

## 1. 项目与约束

- 题目：**基于 LDA 与 BERT 的电商评论细粒度情感分析 —— 以京东手机评论为例**
- 来源：用户提供的题目文本文件 + 《大数据综合实训任务书.docx》+ 《实训报告模板.doc》
- 已确认的四项决策：
  1. 选题：按上述题目，数据用固定种子合成脱敏京东手机评论，不爬取；
  2. 技术栈：轻量 Python + 离线数据（numpy + pytest，无第三方大数据组件）；
  3. GitHub：已推送到 `https://github.com/uuu841/-`（公开）。因代理拦截 github.com 的 Git smart HTTP，改用 `scripts/push_via_api.py` 经 GitHub REST API 推送；PR #1 已合并，3 次 Actions 全部 success；
  4. 人机分工：AI 出 2–3 个候选关键改动补丁，学生本人选择、亲手落盘、测试并写解释。

## 2. 当前完成状态

| 模块 | 状态 | 关键路径 |
|---|---|---|
| M1 立项与需求 | 完成 | `docs/01-立项与需求定义.md`、`docs/02-AI协作方案与决策记录.md` |
| M2 总体设计 | 完成 | `docs/总体设计文档.md` |
| M3 详细设计 | 完成 | `docs/详细设计文档.md` |
| M4 数据层与 LDA | 完成 | `src/jd_aspect_sentiment/data/`、`models/lda.py` |
| M5 BERT 式分类器 | 主体完成 | `src/jd_aspect_sentiment/models/bert_encoder.py`、`models/baseline.py` |
| M6 CLI 与交付 | 完成 | `src/jd_aspect_sentiment/__main__.py`、`README.md`、`requirements.txt` |
| M7 测试/CI/证据 | 完成 | `tests/`、`evidence/`、`scripts/`、`.github/workflows/ci.yml`、`evidence/PR与CI真实证据看板.png` |
| M8 报告 | 初稿完成 | `reports/实训报告初稿.md`（5051 汉字，小结 1754 汉字） |

### 实测结果（主结果：真实京东评论 `C:/Users/李宇/Downloads/data.csv`）

- 原始 69,761 条，清洗后 66,674 条 / 148,361 分句；保留率 95.73%；丢弃 `nickname`，过滤 112 条默认模板
- LDA UCI Coherence = **0.4647**（阈值 ≥0.35）
- 分句级（弱监督银标准）BERT macro-F1 = **0.4813** > TF-IDF+LR 0.3249 = 多数类 0.3249
- 评论级（真实 score 金标准，类别平衡加权）accuracy = **0.8965**、macro-F1 = **0.7523** >> 多数类 0.3042、分句聚合 0.4449
- 痛点 TOP-5：散热、性能、续航、系统、其他；分布守恒 True；`pytest -q` **26 passed**；耗时 547.87 s
- 日志与报告：`evidence/full_run_real.log`、`reports/evaluation.json`、`reports/real_review_eval.json`、`reports/pain_points.md`

### 合成数据对照（离线回归基线，seed=20261012）

- 29,998 条 / 72,806 分句；LDA Coherence 0.4116；BERT macro-F1 0.9519 > TF-IDF+LR 0.9408 > 多数类 0.2430；耗时 335.12 s；归档于 `reports/synthetic_baseline/`

### Git 提交历史

```
本地最新提交（2026-12-25）：e8dee6e 按模板生成实训报告 docx → cd81507 真实数据证据看板
  → ba8b9da 接入真实京东评论数据 → 78f4ac6 本人 P1 关键改动 → ca326b2 → b6fa208 → 49fc3ff → ...
GitHub main 共 11 次提交（head 3158f31），经 REST API 同步；GitHub 侧 SHA 与本地不同
（API 重建对象），但提交信息、时间与文件树一致；PR #1 已合并（c635d74），7 次 Actions 全部 success。
PR: https://github.com/uuu841/-/pull/1 ｜ Actions: https://github.com/uuu841/-/actions
```

## 3. 待办事项（按优先级）

1. **学生本人关键改动（已完成）**：P1 可学习注意力温度，本人提交 `78f4ac6`（GitHub `f50f1b6`），梯度检查 `L0_log_temp` 相对误差 0.0；差异与测试见 `evidence/关键改动_diff.txt`、`evidence/关键改动_pytest.txt`。
2. **GitHub 推送与 PR CI**：已完成，无需再推；如需网页原图，打开 `https://github.com/uuu841/-/pull/1` 与 Actions 页面截屏（已有 API 数据看板 `evidence/PR与CI真实证据看板.png`）。完成后撤销临时 PAT。
3. **真实界面截图**：AI 交互界面截图、里程碑树/测试输出/PR CI 网页原图；不伪造。
4. **终稿 .docx（已生成，仅差封面填写）**：`reports/实训报告.docx` 已按模板排版（宋体小四 12pt、1.5 倍行距、A4、页边距 2cm、正文 6078 汉字、内嵌 3 张证据图、目录一致）。封面「学生姓名」「学号」仍为 `【待填】`，需学生本人填写；如需补充任务书首页与新增截图，可在 Word 中直接插入。
5. **答辩预演**：使用 `python -m jd_aspect_sentiment run --seed <新种子> --n-reviews 5000` 现场改条件→预测→复测；重点准备 `evidence/AI交互与决策摘录.md` 中记录的梯度检查纠错案例。

## 4. 重要经验与坑（避免重复踩）

- Transformer 残差分支梯度必须是 `_layernorm_bwd` 输出的 `dattn_out`，不是 `dx1`；`cls` 取 post-LN 输出。已由 `test_bert_gradient_check_exact` 守护。
- NumPy BLAS 中 `A.T @ B`（小维在前）可能走慢路径；用 `(B.T @ A).T` 或高维优先乘法可提速约 100 倍。
- UCI Coherence 公式为 `log((co+1)*D/(df_i*df_j))`，漏乘 D 会得到大负数。
- `predict_proba` 必须使用训练时固化的 `self.vocab_`，不能对测试集重新建词表。
- 合成数据生成器需保证干净语料内部无内容重复，便于质量报告区分自然重复与注入噪声。

## 5. 关键命令

```bash
cd D:/shixun
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m jd_aspect_sentiment run --input-csv "C:/Users/李宇/Downloads/data.csv"  # 真实数据主结果
PYTHONPATH=src python -m jd_aspect_sentiment run                                              # 合成数据回归对照
bash scripts/offline_verify.sh
GH_TOKEN=<token> python scripts/push_via_api.py uuu841/- main   # 代理拦截 Git smart HTTP 时的 API 推送通道
```
