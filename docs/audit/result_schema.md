# 正式结果字段与粒度

本文件对应 `configs/analysis_protocol.json` 的 landmark-v3 协议。所有 AUROC 和 Brier 均从患者级 `y_true`、`probability` 重算，不在计算中提前舍入。`analysis_id` 标识统计规则；`fit_id` 标识实际拟合输入；`evaluation_id` 标识评价患者、标签与结局版本。

## 通用键与状态

| 字段 | 含义 |
|---|---|
| `task` | `icu_mortality` / `inhosp_mortality` / `aki` / `deterioration` / `escalation`，显示名分别为 ICU Death / Hospital Death / AKI / Deterioration / Escalation。 |
| `model` | `lr` / `rf` / `xgb` / `lgbm` / `mlp`。 |
| `window_h`, `seed` | 入 ICU 后的预测截点（Prediction Landmark）小时数与随机种子；观察窗口（Observation Window）是截点前用于汇集特征的时段。 |
| `state_representation` | `first_measurements`（Initial State）或仅状态增强对照使用的 `first_plus_latest`（Enhanced State）；内部键不变。 |
| `predictor_set` | `clinical_state`（Clinical State）/ `observation`（Observation Process）/ `clinical_state_treatment`（Clinical State And Treatment）/ `full_model`（Full Model）。 |
| `cohort_id`, `split_id`, `endpoint_version` | 队列、患者划分与结局规则的来源身份。 |
| `n`, `n_positive`, `n_negative` | 当前行评价集合的人数与两类结局数。 |
| `evaluable`, `unevaluable_reason` | AUROC 能否计算及原因；单类别时 AUROC 为 NA，Brier 仍可单独计算。 |
| `bootstrap_unit`, `bootstrap_requested`, `bootstrap_valid`, `*_ci_low/high` | 抽样单位、请求次数、有效次数和分位数区间。种子不作为独立患者。 |

临床记录预测增益分解框架（Clinical Record Gain Decomposition, CRGD）按 Clinical State → Clinical State And Treatment → Full Model 的固定输入加入顺序定义：`cpg = AUROC(full_model) − AUROC(clinical_state)`；`tpg = AUROC(clinical_state_treatment) − AUROC(clinical_state)`；`opg = AUROC(full_model) − AUROC(clinical_state_treatment)`；恒有 `cpg = tpg + opg`（数值容差 1e-12）。三者为有符号 AUROC 差值，使用同一患者及标签，不作因果或独立信息贡献解释。Observation Process 输入组仅含观察过程信息，不包含临床测量数值本身，单独评价其预测力，不参与分解。Treatment 指已记录治疗信息（Recorded Treatment Information）。`Brier Score Difference = Brier(full_model) − Brier(clinical_state_treatment)`，正值表示概率误差增加，与 CRGD 代数关系独立。

初始临床状态表征（Initial Clinical State Representation）由人口统计学信息以及观察窗口内首次可用的生理和实验室测量值构成。增强临床状态表征（Enhanced Clinical State Representation）在原有特征基础上纳入预测截点前最新可用的六项生命体征。图内简称 Initial State 和 Enhanced State；Initial State 不是入院时的真实状态。完整对照和图内名称见 [`fig/terminology.md`](../../fig/terminology.md)。

## CRGD 衍生指标与实验维度

| 显示名称 | 字段 | 定义及方向 |
|---|---|---|
| OPG State Change | `state_opg_change` | Enhanced State OPG − Initial State OPG；负值表示增强状态后 OPG 缩小。 |
| OPG Transfer Change | `transfer_opg_change` | 外部 OPG − 内部 OPG；负值表示外部收缩。 |
| OPG Age Gap | `opg_age_gap` | OPG(>80) − OPG(<45)；正值表示最高龄组更高。 |
| OPG Age Gap Change | `opg_age_gap_change` | 外部 OPG Age Gap − 内部 OPG Age Gap。 |
| OPG Reversal Rate | `opg_reversal_rate` | 内部五种子平均 OPG 为正的可评价配置中，外部五种子平均 OPG 转负的比例。 |

| 实验 | 评价维度 | 核心指标 |
|---|---|---|
| Exp1 | Predictive Value Of Observation Information | OPG |
| Exp2 | Observation Gain Under Matching And State Enhancement | OPG、OPG State Change |
| Exp3 | Gain Decomposition And Transferability | CPG、TPG、OPG、OPG Transfer Change |
| Exp4 | Population Heterogeneity In Observation Gain | OPG、OPG Age Gap、OPG Age Gap Change |
| Exp5 | Discrimination And Probability Error | OPG、Brier Score Difference |

全部差值保留符号。不可评价配置保留缺失值及原因，不填零。原始冻结输出采用旧列名；新代码写入和现行图件采用上述字段，`fig/prepare_data.py` 在读取冻结结果时一次映射。

## 数据与来源审计

| 文件 | 一行代表 | 关键内容 |
|---|---|---|
| `outputs/age_correction_audit.json` | 窗口 | 入科年龄修正人数，确保锚定年龄不直接用于年龄层。 |
| `outputs/riskset_audit.csv` | 数据集×窗口 | 成人索引住院、截点前离科/死亡/日期不确定排除与最终人数。 |
| `outputs/stage_data_verification.json` | 数据集×窗口 | 暂存数据规范结局、年龄及空生命体征未知标签校验。 |
| `outputs/endpoint_eligibility.csv` | 数据集×窗口×任务 | 结局定义、已知/未知人数、阳性/阴性与未知原因类别。 |
| `outputs/unknown_reason_summary.csv` | 数据集×窗口×任务×互斥原因 | 各未知原因人数及首个适用原因的归类优先级。 |
| `outputs/data_impact.csv` | 数据集×窗口×任务 | 新旧人数、事件数、新增/移除住院、可确定与未知结局数。 |
| `outputs/repair_data_impact.csv` | 数据集×窗口×正式字段或任务 | 前后覆盖、非零人数、标签阳性/未知及共同住院改变人数。 |
| `outputs/feature_contract.csv` | 每个模型、匹配、分层或结局字段 | 临床含义、两个原始来源、单位、可用时间、零与未知语义和修复决定。 |
| `outputs/field_dictionary_identity.json` | 字典版本 | 本机 MIMIC-IV 2.2 两份字典的 SHA。 |
| `outputs/source_error_audit.csv` | 窗口 | 错误胸片、真实胸片操作及血培养标本的时间可用性分布。 |
| `outputs/retrain_plan.csv.gz` | 2,520 个模型配置 | 原/新拟合身份、逐分割人数/事件、特征顺序、重训/重推原因及最终状态。 |
| `data/processed/raw_rebuild_manifest.json` | 原始重建 | raw→事件缓存→队列表的来源身份与固定 split 来源。 |
| `outputs/feature_impact.csv` | 数据集×窗口×输入组或结局 | 共同住院实际数值或标签改变人数。 |
| `outputs/split_impact.csv` | MIMIC 任务×窗口×种子 | 新旧 train/validation/test 人数与阳性数。 |
| `outputs/legacy_split_conflicts.csv` | 整批患者登记 | 上一轮固定患者登记与本轮登记的共同人数及冲突人数；冲突应为 0。 |
| `outputs/data_source_manifest.json` | 处理文件 | 处理数据 SHA、原始档案校验清单、字典 SHA 和事件缓存身份。 |
| `outputs/prescription_poe_linkage_audit.json` | 3 h 风险集所关联的全部住院处方 | POE 医嘱时间关联分子、分母；并非截点前处方单独关联率。 |
| `outputs/model_registry.csv.gz` | 一个拟合组 | `fit_id`、模型/预处理器/预测 SHA、拟合来源及人数。 |
| `outputs/validation_report.json` | 整批实验 | 完成模型数、外部概率数与验收失败清单。 |
| `outputs/run_log.jsonl` | 运行阶段事件 | 真实命令、代码提交/哈希、开始/完成/失败与错误。 |

患者划分登记与最新生命体征侧表保存于本地 `data/processed/`；模型、预处理器、完整内部与外部患者概率及各组 manifest 保存于本地 `outputs/models/tabular/`。患者级文件不推送远端。

## Exp1–Exp5

| 文件 | 一行代表 | 关键指标或规则 |
|---|---|---|
| `exp1/model_metrics.csv.gz` | 任务×算法×窗口×种子×四输入组 | AUROC、Brier、`fit_source`。期望 2,500 行。 |
| `exp1/gain_metrics.csv.gz` | 任务×算法×窗口×种子 | 三增益、Brier 改善、主预设配置 2,000 次同患者同步区间；其余网格点估计。期望 625 行。 |
| `exp1/config_summary.csv.gz` | 任务×算法×窗口 | 五种子均值、`n_seeds`、`complete_config`。 |
| `exp2/balance.csv` | 窗口×种子×阶段×匹配协变量 | 基础匹配前后 SMD 与缺失情况。 |
| `exp2/matched_task_balance.csv.gz` | 任务×窗口×种子 | 125 组基础配对数、标签过滤保留对数、重配后最终配对数、事件、最终最大绝对 SMD 与资格。 |
| `exp2/matched_task_balance_covariates.csv.gz` | 任务×窗口×种子×阶段×协变量 | 最终匹配人口每一项协变量的 SMD 和缺失覆盖。 |
| `exp2/matched_metrics.csv.gz` | 任务×算法×窗口×种子×输入组 | 最终标签可评价匹配对指标、模型来源及平衡是否合格。 |
| `exp2/matched_contrasts.csv.gz` | 任务×算法×窗口×种子 | 三增益与按匹配对同步抽样区间。 |
| `exp2/state_control_metrics.csv.gz` | 五任务×五算法×24 h×五种子×两状态×两输入组 | 500 条 AUROC/Brier 指标；250 条原状态来自冻结主网格，250 条为增强状态。 |
| `exp2/state_control_contrasts.csv.gz` | 五任务×五算法×24 h×五种子 | 125 条四预测严格配对对照；2000 次同步患者重采样及有效/无效次数。 |
| `exp2/state_control_summary.csv.gz` | 五任务×五算法×24 h | 25 条五种子描述性均值、标准差与配置完整性。 |
| `exp2/state_control_coverage.csv` | 窗口×生命体征 | 原风险集最新可用值覆盖人数与比例。 |
| `exp2/state_control_task_coverage.csv.gz` | 任务×24 h×生命体征 | 任务已知标签人数、未知数、事件数和六项最新生命体征覆盖。 |
| `exp2/state_control_model_refs.csv.gz` | 状态模型指标键 | 原主模型与增强模型的拟合、预测和评价身份。 |
| `exp2/context_metrics.csv.gz`, `exp2/diagnosis_metrics.csv.gz` | 入院情境或截点前录入诊断分层 | 扩展分析增益；诊断未录入不等于疾病缺失。 |
| `exp3/gain_components.csv.gz` | 内部配置×种子 | 来源分解的内部三增益。 |
| `exp3/transfer_components.csv.gz` | 医院×配置×种子 | 同行外部减内部三来源变化。 |
| `exp3/transfer_summary.csv.gz` | 任务 | 完整种子配置先等权、医院再等权的转移变化及5,000 次医院抽样区间。 |
| `exp4/age_metrics.csv.gz` | 内部/外部汇集/逐医院×四年龄层×配置×种子 | 分层 AUROC 与增益。 |
| `exp4/age_contrasts.csv.gz` | 环境×配置×种子 | `>80` 减 `<45` 的 OPG 与年龄层内患者区间。 |
| `exp4/age_transfer_contrasts.csv.gz` | 外部环境×配置×种子 | 外部年龄差减内部年龄差及配对区间。 |
| `exp4/age_gap_summary.csv.gz`, `exp4/age_transfer_summary.csv.gz` | 环境×配置 | 五种子均值与完整性。 |
| `exp4/age_eligibility.csv` | 环境×年龄层×配置×种子 | 人数、事件数与分层资格。 |
| `exp5/hospital_metrics.csv.gz` | 医院×配置×种子 | 四输入组 AUROC/Brier、三增益、主资格与敏感性资格。 |
| `exp5/hospital_reversal.csv.gz` | 医院×任务 | 内部正增益且外部可评估配置中，外部负增益的分子、分母与比例。 |
| `exp5/hospital_summary.csv.gz` | 任务×医院资格版本 | 完整配置先跨种子均值、医院内配置等权、医院间等权及5,000 次医院抽样区间。 |
| `exp5/hospital_eligibility.csv` | 医院×任务×窗口 | 主资格 `n≥100、阳性≥5、阴性≥5` 与各类至少 50 的敏感性资格。 |
| `exp5/probability_metrics.csv.gz` | 五任务×五算法×24 h×五种子×内部/外部范围×两输入组×概率版本 | AUROC、Brier、有效状态及冻结拟合与校准身份。 |
| `exp5/probability_contrasts.csv.gz` | 同任务/算法/种子/范围/概率版本配对两输入组 | OPG、Brier Score Difference 与冻结旧方向 Brier 值；合格医院附五种子同步患者抽样区间。 |
| `exp5/probability_summary.csv.gz` | 任务×算法×医院或医院等权总体×概率版本 | 五种子均值、合格医院数；总体区间为 5000 次医院等权重采样。 |
| `exp5/calibration_maps.csv.gz` | 五任务×五算法×24 h×五种子×两输入组 | 250 个源验证集拟合或核验复用的映射、来源身份、收敛审计与文件 SHA。 |
| `exp5/calibration_convergence_audit.csv.gz` | 每个校准映射 | 独立复算系数、迭代次数和收敛警告。 |
| `exp5/calibration_probability_audit.csv.gz` | 任务×算法×种子×输入组×数据集 | 校准前后非有限值、裁剪和新增并列概率审计。 |
| `exp5/calibration_metrics.csv.gz` | 内部测试或外部医院×校准前/后/源验证集常数×配置 | AUROC、Brier、校准截距/斜率诊断及不可估计原因。 |
| `exp5/calibration_bins.csv.gz` | 同配置×概率分箱 | 可靠性曲线需要的样本数、平均概率、观察事件率。 |
| `exp5/calibration_summary.csv.gz` | 数据集×任务×算法×输入组×范围×概率版本 | 患者汇集或合格医院指标均值；医院等权正式差值见 `probability_summary.csv.gz`。 |

外部两项死亡结局为主分析；AKI、Deterioration、Escalation 是完整保留的探索性结果，定义差异见协议与不确定性审计。

本轮 `calibrate` 是显式独立阶段：映射只读取源医院验证集概率与标签；`evaluate` 只读取已冻结映射。状态增强 20 个拟合仍单独计数，映射不计入主模型拟合。内部五个种子测试患者不同，不能套用外部共享患者的同步矩阵抽样。

公开轻量包保存在 `outputs/landmark_v3_public_evidence.zip`。该包仅收代码、合成测试、协议、官方非患者字典摘录和汇总证据；患者级概率、真实患者键、完整匹配对与权重仅保存在本地。

专项正式展示为 `opg = AUROC_full − AUROC_reference` 与 `Brier Score Difference = Brier_full − Brier_reference`。冻结历史表中的 `observation_gain` 和 `brier_improvement` 保留原字节，读取后映射或按方向转换；不在新绘图数据中传播旧增益名。原始与源校准概率由 `variant` 分开，`task/model/window_h/seed/predictor_set/state_representation` 是模型与映射的完整配置键；评价记录另含 `dataset/scope/hospital_id/variant`。外部 AKI、Deterioration 与 Escalation 维持探索性终点标记。

`outputs/specialty_all_artifact_sha256.json` 列出本轮全部新增增强模型、映射、校准概率和正式表的文件散列；这些患者级概率与模型权重文件仅留本机，公开仓库只提交散列清单。

当前 `outputs/figure_data` 与 `outputs/figure_statistics` 仍为历史结果目录，尚未迁移或删除；现行 23 幅图只使用 `fig/<panel>/plot_data.csv.gz`。
