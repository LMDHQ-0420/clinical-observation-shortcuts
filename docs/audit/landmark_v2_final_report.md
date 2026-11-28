# Landmark v2 正式实验结果与证据边界

本报告对应 `landmark-v2-20261128`。正式流程已完成 `prepare → plan → train → infer → evaluate → collect → validate → promote`，`outputs/validation_report.json` 的状态为 `complete`、失败项为 0，`outputs/formal_release_manifest.json` 确认覆盖式替换完成。表内数值按正式 CSV 原始精度计算，展示时保留五至六位小数。

## 1. 实际计算与来源

| 项目 | 本轮实际完成 |
|---|---:|
| 主网格 | 5 任务×5 算法×5 窗口×5 种子×4 输入组 = 2,500 个新拟合 |
| 状态增强 | 20 个额外新拟合；另 20 个原状态对照直接引用主网格 |
| 旧权重复用 | 0；新风险集、结局与输入时间规则使旧拟合身份失效 |
| 外部患者概率 | 2,500 组冻结模型重新推理；来源 `frozen_model_inference` |
| 验证 | 2,520/2,520 模型、2,500/2,500 外部预测，SHA 与必要结果表核验失败 0 |

每组模型、预处理器、内部与外部患者概率及 manifest 保存在本地 `outputs/models/tabular/`，不推送含患者的文件。`outputs/model_registry.csv.gz` 给出每组 `fit_id`、来源和文件 SHA；`outputs/run_log.jsonl` 记录真实命令、代码提交、开始、完成和失败事件。运行中曾有两次 `prepare` 代码错误，修复后通过；`evaluate` 的两次并行进程失败定位为 pandas 对一份结构完整、SHA 正确的患者 CSV 自动推断类型时发生段错误，改用显式类型读取后完整运行通过。中途为缩短独立统计任务耗时，使用子阶段续跑保留已完成产物；没有跳过失败配置。

## 2. 正式数据与结局

索引成人 ICU 住院先确定，再按截点仍存活、仍在 ICU 形成风险集。3/6 h 不再用将来能否住满 12 h 决定入组；18/24 h 排除截点前离科者。MIMIC 使用首次成人 ICU 入科时间；eICU 使用最小 `unitvisitnumber`，同值以 stay ID 破平。固定 split registry 有 50,641 位 MIMIC 患者×5 种子共 253,205 行；原有可比较患者的 125 组旧划分冲突数为 0，新患者按患者 ID 与种子的无标签 SHA 规则分配。

| 数据集 | 截点 | 旧人数 | 正式人数 | 新增住院 | 移除住院 |
|---|---:|---:|---:|---:|---:|
| MIMIC | 3 h | 49,020 | 50,641 | 1,635 | 14 |
| MIMIC | 6 h | 49,020 | 50,264 | 1,276 | 32 |
| MIMIC | 12 h | 49,020 | 48,865 | 0 | 155 |
| MIMIC | 18 h | 49,020 | 45,442 | 0 | 3,578 |
| MIMIC | 24 h | 49,020 | 40,016 | 0 | 9,004 |
| eICU | 3 h | 130,416 | 135,045 | 15,825 | 11,196 |
| eICU | 6 h | 130,416 | 132,546 | 13,326 | 11,196 |
| eICU | 12 h | 130,416 | 125,969 | 6,786 | 11,233 |
| eICU | 18 h | 130,416 | 114,276 | 6,187 | 22,327 |
| eICU | 24 h | 130,416 | 96,447 | 5,344 | 39,313 |

全部窗口与任务的事件、可确定和未知人数见 `outputs/data_impact.csv`、`outputs/endpoint_eligibility.csv`；截点前离科/死亡的排除分解见 `outputs/riskset_audit.csv`。24 h 截点的结局可确定性如下：

| 数据集 | 结局 | 已知 | 阳性 | 未知 |
|---|---|---:|---:|---:|
| MIMIC | ICU Death | 39,778 | 2,347 | 238 |
| MIMIC | Hospital Death | 39,778 | 3,662 | 238 |
| MIMIC | AKI | 34,551 | 5,670 | 5,465 |
| MIMIC | Deterioration | 24,779 | 12,442 | 15,237 |
| MIMIC | Escalation | 24,200 | 7,088 | 15,816 |
| eICU | ICU Death | 96,442 | 5,362 | 5 |
| eICU | Hospital Death | 95,499 | 9,046 | 948 |
| eICU | AKI | 35,985 | 9,654 | 60,462 |
| eICU | Deterioration | 14,156 | 7,223 | 82,291 |
| eICU | Escalation | 55,627 | 1,541 | 40,820 |

输入只使用截点前可用记录：MIMIC 同时有测量和入库时间时取较晚者；处方须有截点前 POE 医嘱时间；eICU 检验取结果与修订偏移的较晚者。MIMIC 年龄按入科年份修正，原始首成人住院中有 13,459 人与锚定年龄不同、2,519 人跨年龄层。六个最新生命体征不因缺失而删患者；24 h 覆盖率为 99.24%–99.83%，3 h 为 75.00%–87.37%，逐项人数见 `outputs/exp2/state_control_coverage.csv`。输入和处理数据 SHA 见 `outputs/data_source_manifest.json`，新旧特征变化见 `outputs/feature_impact.csv`。

## 3. Exp1、Exp2 与 Exp4

Exp1 生成 2,500 行模型指标、625 行逐种子配对增益、125 行完整五种子摘要。以下为 24 h 两项死亡结局的五种子均值；`Observation Gain` 为 Full Model 减 Clinical State + Treatment 的 AUROC：

| 结局 | 算法 | 参考 AUROC | Full AUROC | Observation Gain | Brier 改善 |
|---|---|---:|---:|---:|---:|
| ICU Death | LR | 0.804631 | 0.850636 | 0.046004 | 0.021844 |
| ICU Death | LightGBM | 0.817376 | 0.863238 | 0.045862 | 0.020938 |
| Hospital Death | LR | 0.783054 | 0.812907 | 0.029853 | 0.013228 |
| Hospital Death | LightGBM | 0.810646 | 0.837064 | 0.026417 | 0.017182 |

Exp2 重新匹配全部 25 个窗口×种子，共 75,624 对。匹配后协变量最大绝对 SMD 为 0.099345，所有 25 组低于 0.1；任务结局筛选后实际可评估配对数为 811–3,380。匹配模型指标 2,500 行、配对增益 625 行、入院情境 2,500 行；截点前录入诊断扩展 3,750 行。诊断类别可重叠，`not_recorded` 不表示没有疾病。

状态增强对照包含 Hospital Death、24 h、LR/LightGBM、5 种子、两状态表征和两输入组。以下均先按种子计算再求五种子均值；配对患者区间保留在 `outputs/exp2/state_control_contrasts.csv.gz`，不把五种子当作五倍独立患者。

| 算法 | 参考 AUROC 增量 | Full AUROC 增量 | 增强前 Observation Gain | 增强后 Observation Gain | 增强后减增强前 |
|---|---:|---:|---:|---:|---:|
| LR | +0.006593 | +0.004025 | 0.029853 | 0.027285 | −0.002568 |
| LightGBM | +0.021396 | +0.012876 | 0.026417 | 0.017898 | −0.008519 |

Exp4 保存 474,800 行内部/外部患者汇集/逐医院年龄层指标、20,775 行年龄差对比和 20,150 行年龄差转移对比；全部 4,155 行年龄差摘要与 4,030 行转移摘要均有完整五种子。以 Hospital Death、24 h 为例，年龄差定义为 `>80` 减 `<45` 的 Observation Gain：

| 算法 | 内部年龄差 | 外部患者汇集年龄差 | 外部减内部 |
|---|---:|---:|---:|
| LR | +0.024480 | −0.015445 | −0.039925 |
| LightGBM | +0.026817 | −0.034224 | −0.061041 |

此表的外部列是患者汇集估计；逐医院年龄差及其实际可评估医院数另见 `outputs/exp4/age_gap_summary.csv.gz`、`age_transfer_summary.csv.gz`、`age_eligibility.csv`，不能把两种权重口径混用。

## 4. Exp5 概率误差与 Exp3 转移

Exp5 医院指标有 124,875 行，外部数据出现 208 个医院 ID。主资格为每医院当前任务/窗口 `n≥100、阳性≥5、阴性≥5`；敏感性资格要求阳性和阴性各至少 50。Hospital Death、24 h 的 207 家有标签医院中，基础资格 148 家、敏感性资格 58 家。以下概率主分析固定在这 148 家医院、24 h Hospital Death、LR/LightGBM 五种子，先跨种子再医院等权；区间按医院抽样 200 次，均为有效抽样。

| 算法 | 参考 AUROC | Full AUROC | AUROC 增益 [95% CI] | 参考 Brier | Full Brier | Brier 改善 [95% CI] |
|---|---:|---:|---|---:|---:|---|
| LR | 0.721428 | 0.750973 | 0.029545 [0.023733, 0.034613] | 0.200593 | 0.153684 | 0.046909 [0.043629, 0.051121] |
| LightGBM | 0.739439 | 0.744093 | 0.004654 [−0.000624, 0.010141] | 0.142172 | 0.091346 | 0.050826 [0.047454, 0.053970] |

医院等权的全部算法×窗口主分析和 Exp3 同配置来源转移如下。`n_configs` 是纳入医院内满足完整五种子的算法×窗口配置数之和；括号为医院抽样区间。

| 外部主结局 | 合格医院 | `n_configs` | 外部 Observation Gain [95% CI] | 外部减内部 [95% CI] |
|---|---:|---:|---|---|
| ICU Death | 152 | 3,640 | 0.013622 [0.008563, 0.018447] | −0.015931 [−0.020850, −0.011289] |
| Hospital Death | 165 | 3,980 | 0.006803 [0.003661, 0.009880] | −0.012569 [−0.015290, −0.009295] |

Exp3 的内部来源 625 行、医院转移 124,875 行、任务汇总 5 行；三个增益的同行加和与转移加和均通过核验。AKI、Deterioration、Escalation 的外部表保留全量行与不可评估原因，但属于探索性分析，不能与内部终点直接等同。Brier 改善表示总体概率误差下降，不能单独称为校准改善。

## 5. 交付文件、复现与未确定事项

- 正式协议与来源：`outputs/analysis_protocol.json`、`outputs/data_source_manifest.json`、`outputs/model_registry.csv.gz`、`outputs/run_log.jsonl`、`outputs/validation_report.json`、`outputs/formal_release_manifest.json`。
- Exp1：`outputs/exp1/model_metrics.csv.gz`、`gain_metrics.csv.gz`、`config_summary.csv.gz`。
- Exp2：`outputs/exp2/` 内平衡、匹配、入院情境、诊断扩展、状态增强指标/配对区间与最新生命体征覆盖率。
- Exp3：`outputs/exp3/` 内部来源、同行外部变化与医院等权汇总。
- Exp4：`outputs/exp4/` 年龄指标、年龄差、转移、完整性和年龄层资格。
- Exp5：`outputs/exp5/` 医院指标、资格、反转比例、概率指标/配对区间与汇总。完整字段和表粒度见 `docs/audit/result_schema.md`。

从原始数据重跑时，在仓库 `code/` 目录、满足 `requirements.txt` 后执行以下命令；`run_formal.py` 按阶段记录真实命令并支持从失败阶段/评价子阶段续跑。原始数据与患者级概率留在本地，不上传 Git。

```bash
python scripts/build_poe_times.py --config configs/default.yaml
python scripts/build_cohort.py --config configs/default.yaml --dataset mimic --output-dir data/processed/landmark_v2_staging
python scripts/build_cohort.py --config configs/default.yaml --dataset eicu --output-dir data/processed/landmark_v2_staging
python scripts/audit_prescription_poe_linkage.py
python scripts/run_formal.py --stage run --workers 8
```

本轮 `fig/` 的 129 个文件在覆盖前后均与开始时保存的 SHA 一致；没有修改论文或图件。旧格式结果表已从正式 `outputs/exp1`–`outputs/exp5` 目录清除。正式目录替换后，暂存目录不再保留第二份结果。

**仍未确定、不能外推的事项：**eICU 缺乏跨不同住院的完整绝对 ICU 入科时间，当前访次索引规则不能证明真实历史首次入院；其生命体征没有独立入库时刻，药物表记录医嘱而非实际给药。MIMIC 的 `patients.dod` 只有日期精度，不能替代小时级死亡时间；MIMIC 的入库/POE 时间不能证明医生实际阅读或床旁给药。全量住院内处方与 POE 时间关联率为 4,700,945/4,784,714（98.2492%），**这不是截点前处方子集的关联率**；后者尚未单独核查。未知结局的总数和原因类别已保存，但所有未知原因尚无互斥逐类人数分解。原始压缩档案的逐个 SHA 未在本轮重新计算，来源清单中 `individual_archive_sha256_verified=false`。这些限制及原始字段依据详见 `docs/audit/landmark_v2_uncertainties.md`。
