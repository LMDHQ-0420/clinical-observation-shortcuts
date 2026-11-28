# 正式结果字段与粒度

本文件对应 `configs/analysis_protocol.json` 的 landmark-v2 协议。所有 AUROC 和 Brier 均从患者级 `y_true`、`probability` 重算，不在计算中提前舍入。`analysis_id` 标识统计规则；`fit_id` 标识实际拟合输入；`evaluation_id` 标识评价患者、标签与结局版本。

## 通用键与状态

| 字段 | 含义 |
|---|---|
| `task` | `icu_mortality` / `inhosp_mortality` / `aki` / `deterioration` / `escalation`，显示名分别为 ICU Death / Hospital Death / AKI / Deterioration / Escalation。 |
| `model` | `lr` / `rf` / `xgb` / `lgbm` / `mlp`。 |
| `window_h`, `seed` | 预测截点小时数与随机种子。 |
| `state_representation` | `first_measurements` 或仅状态增强对照使用的 `first_plus_latest`。 |
| `predictor_set` | `clinical_state` / `observation` / `clinical_state_treatment` / `full_model`。 |
| `cohort_id`, `split_id`, `endpoint_version` | 队列、患者划分与结局规则的来源身份。 |
| `n`, `n_positive`, `n_negative` | 当前行评价集合的人数与两类结局数。 |
| `evaluable`, `unevaluable_reason` | AUROC 能否计算及原因；单类别时 AUROC 为 NA，Brier 仍可单独计算。 |
| `bootstrap_unit`, `bootstrap_requested`, `bootstrap_valid`, `*_ci_low/high` | 抽样单位、请求次数、有效次数和分位数区间。种子不作为独立患者。 |

`observation_gain = AUROC(full_model) − AUROC(clinical_state_treatment)`；`treatment_gain = AUROC(clinical_state_treatment) − AUROC(clinical_state)`；`combined_gain = observation_gain + treatment_gain`；`brier_improvement = Brier(clinical_state_treatment) − Brier(full_model)`。正 Brier 改善只表示总体概率误差下降。

## 数据与来源审计

| 文件 | 一行代表 | 关键内容 |
|---|---|---|
| `outputs/age_correction_audit.json` | 窗口 | 入科年龄修正人数，确保锚定年龄不直接用于年龄层。 |
| `outputs/riskset_audit.csv` | 数据集×窗口 | 成人索引住院、截点前离科/死亡/日期不确定排除与最终人数。 |
| `outputs/stage_data_verification.json` | 数据集×窗口 | 暂存数据规范结局、年龄及空生命体征未知标签校验。 |
| `outputs/stage_migration_audit.json` | 数据集×窗口 | 本轮已启动旧进程产物的一次性修正记录；新运行不需该步骤。 |
| `outputs/endpoint_eligibility.csv` | 数据集×窗口×任务 | 结局定义、已知/未知人数、阳性/阴性与未知原因类别。 |
| `outputs/data_impact.csv` | 数据集×窗口×任务 | 新旧人数、事件数、新增/移除住院、可确定与未知结局数。 |
| `outputs/feature_impact.csv` | 数据集×窗口×输入组或结局 | 共同住院实际数值或标签改变人数。 |
| `outputs/split_impact.csv` | MIMIC 任务×窗口×种子 | 新旧 train/validation/test 人数与阳性数。 |
| `outputs/legacy_split_conflicts.csv` | 任务×窗口×种子 | 旧归属与统一登记表冲突人数。 |
| `outputs/data_source_manifest.json` | 处理文件 | 处理数据 SHA、原始档案校验清单来源。 |
| `outputs/prescription_poe_linkage_audit.json` | 3 h 风险集所关联的全部住院处方 | POE 医嘱时间关联分子、分母；并非截点前处方单独关联率。 |
| `outputs/model_registry.csv.gz` | 一个拟合组 | `fit_id`、模型/预处理器/预测 SHA、拟合来源及人数。 |
| `outputs/validation_report.json` | 整批实验 | 完成模型数、外部概率数与验收失败清单。 |
| `outputs/run_log.jsonl` | 运行阶段事件 | 真实命令、代码提交/哈希、开始/完成/失败与错误。 |

患者划分登记与最新生命体征侧表保存于本地 `data/processed/`；模型、预处理器、完整内部与外部患者概率及各组 manifest 保存于本地 `outputs/models/tabular/`。患者级文件不推送远端。

## Exp1–Exp5

| 文件 | 一行代表 | 关键指标或规则 |
|---|---|---|
| `exp1/model_metrics.csv.gz` | 任务×算法×窗口×种子×四输入组 | AUROC、Brier、`fit_source`。期望 2,500 行。 |
| `exp1/gain_metrics.csv.gz` | 任务×算法×窗口×种子 | 三增益、Brier 改善、同患者同步区间。期望 625 行。 |
| `exp1/config_summary.csv.gz` | 任务×算法×窗口 | 五种子均值、`n_seeds`、`complete_config`。 |
| `exp2/balance.csv` | 窗口×种子×阶段×匹配协变量 | 匹配前后 SMD 与缺失情况。 |
| `exp2/matched_metrics.csv.gz` | 任务×算法×窗口×种子×输入组 | 可确定结局的完整匹配对指标、模型来源。 |
| `exp2/matched_contrasts.csv.gz` | 任务×算法×窗口×种子 | 三增益与按匹配对同步抽样区间。 |
| `exp2/state_control_metrics.csv.gz` | 两算法×五种子×两状态×两输入组 | 40 个模型的 AUROC 与 Brier；含 20 个主网格基线。 |
| `exp2/state_control_contrasts.csv.gz` | 两算法×五种子 | 两状态 Observation Gain、前后变化与四模型同步区间。 |
| `exp2/state_control_summary.csv.gz` | 两算法 | 先跨五种子求均值及配置完整性。 |
| `exp2/state_control_coverage.csv` | 窗口×生命体征 | 最新可用值的覆盖人数与比例。 |
| `exp2/context_metrics.csv.gz`, `exp2/diagnosis_metrics.csv.gz` | 入院情境或截点前录入诊断分层 | 扩展分析增益；诊断未录入不等于疾病缺失。 |
| `exp3/gain_components.csv.gz` | 内部配置×种子 | 来源分解的内部三增益。 |
| `exp3/transfer_components.csv.gz` | 医院×配置×种子 | 同行外部减内部三来源变化。 |
| `exp3/transfer_summary.csv.gz` | 任务 | 完整种子配置先等权、医院再等权的转移变化及医院抽样区间。 |
| `exp4/age_metrics.csv.gz` | 内部/外部汇集/逐医院×四年龄层×配置×种子 | 分层 AUROC 与增益。 |
| `exp4/age_contrasts.csv.gz` | 环境×配置×种子 | `>80` 减 `<45` 的 Observation Gain 与年龄层内患者区间。 |
| `exp4/age_transfer_contrasts.csv.gz` | 外部环境×配置×种子 | 外部年龄差减内部年龄差及配对区间。 |
| `exp4/age_gap_summary.csv.gz`, `exp4/age_transfer_summary.csv.gz` | 环境×配置 | 五种子均值与完整性。 |
| `exp4/age_eligibility.csv` | 环境×年龄层×配置×种子 | 人数、事件数与分层资格。 |
| `exp5/hospital_metrics.csv.gz` | 医院×配置×种子 | 四输入组 AUROC/Brier、三增益、主资格与敏感性资格。 |
| `exp5/hospital_reversal.csv.gz` | 医院×任务 | 内部正增益且外部可评估配置中，外部负增益的分子、分母与比例。 |
| `exp5/hospital_summary.csv.gz` | 任务×医院资格版本 | 完整配置先跨种子均值、医院内配置等权、医院间等权及医院抽样区间。 |
| `exp5/hospital_eligibility.csv` | 医院×任务×窗口 | 主资格 `n≥100、阳性≥5、阴性≥5` 与各类至少 50 的敏感性资格。 |
| `exp5/probability_metrics.csv.gz` | 住院死亡 24h×LR/LightGBM×五种子×医院×两输入组 | AUROC、Brier 与来源。 |
| `exp5/probability_contrasts.csv.gz` | 同配置×医院×种子 | Observation Gain、Brier 改善；合格医院附五种子同步患者抽样区间。 |
| `exp5/probability_summary.csv.gz` | 模型×医院或医院等权总体 | 五种子均值、可评估医院数与患者/医院区间。 |

外部两项死亡结局为主分析；AKI、Deterioration、Escalation 是完整保留的探索性结果，定义差异见协议与不确定性审计。
