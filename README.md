# Clinical Record Gain Decomposition in Medical AI

本仓库分析 ICU 预测模型对观察行为、治疗和临床状态的依赖。正式结果采用按预测截点重建的成人风险集；每个截点只使用此前可获得的输入。数据来自 MIMIC-IV 2.2 和 eICU-CRD 2.0，本地原始数据不随仓库发布。

## 正式方案

- 任务：ICU Death、Hospital Death、AKI、Deterioration、Escalation。Deterioration 是操作性恶化终点，不表示脓毒症诊断。
- 算法：Logistic Regression (LR)、Random Forest (RF)、Extreme Gradient Boosting (XGBoost)、Light Gradient Boosting Machine (LightGBM)、Multilayer Perceptron (MLP)；预测截点为入 ICU 后 3/6/12/18/24 h；种子 42–46。
- 四输入组的正式显示名依次为 Clinical State（临床状态）、Observation Process（观察过程）、Clinical State And Treatment（临床状态与治疗信息）和 Full Model（完整模型）；对应内部配置键仍为 `clinical_state`、`observation`、`clinical_state_treatment`、`full_model`。Observation Process 仅使用观察过程信息，不包含临床测量数值本身；Treatment 指已记录治疗信息（Recorded Treatment Information）。
- 临床记录预测增益分解框架（Clinical Record Gain Decomposition, CRGD）：`cpg = AUROC(full_model) − AUROC(clinical_state)`；`tpg = AUROC(clinical_state_treatment) − AUROC(clinical_state)`；`opg = AUROC(full_model) − AUROC(clinical_state_treatment)`。三者为同一评价人群上的有符号 AUROC 差值，满足 `cpg = tpg + opg`。`observation` 输入组单独评价，不参与分解。CRGD 按固定输入顺序定义，不作因果解释。
- 概率误差：`Brier Score Difference = Brier(full_model) − Brier(clinical_state_treatment)`；正值表示总体 Brier 误差增加，独立于 CRGD。
- 外部主分析只将两项死亡结局解释为跨医院验证；其余三项完整保留为探索性结果。

[正式结果报告](docs/audit/landmark_v2_final_report.md)、[证据与未确定事项](docs/audit/landmark_v2_uncertainties.md) 和 [结果字段说明](docs/audit/result_schema.md) 逐项记录原始字段能支持的结论及不能直接证明的时间语义。正式定义、bootstrap、患者划分见 `outputs/analysis_protocol.json`；逐窗口人数变化与排除原因见 `outputs/data_impact.csv`、`outputs/riskset_audit.csv`、`outputs/split_impact.csv`、`outputs/feature_impact.csv`。

## 运行

在 `code/` 目录、安装 `requirements.txt` 后执行。原始文件放在配置中的 `data/raw/` 路径。

```bash
python scripts/build_poe_times.py
python scripts/build_cohort.py --config configs/default.yaml --dataset mimic --output-dir data/processed/landmark_v2_staging
python scripts/build_cohort.py --config configs/default.yaml --dataset eicu --output-dir data/processed/landmark_v2_staging
python scripts/audit_prescription_poe_linkage.py
```

原主网格历史流程的源码保留；当前扩展专项请使用下方独立阶段入口。旧单任务 `run_formal.py --stage run` 已加保护，避免覆盖扩展后的专项表。`train` 按每个具体输入组的 `fit_id` 与模型、预处理器 SHA 续跑；`infer` 只读取已完成权重；`evaluate/collect/validate` 不隐式训练或推理。正式总流程在 staging 内完成校验后再替换正式产物。

## 24 h 五任务五算法专项扩展

当前专项范围由 `configs/analysis_protocol.json` 的 `specialty_expansion` 唯一管理。初始临床状态表征（Initial Clinical State Representation，图内为 Initial State）由人口统计学信息和观察窗口内首次可用的生理及实验室测量值构成。增强临床状态表征（Enhanced Clinical State Representation，图内为 Enhanced State）在此基础上增加预测截点前最新可用的六项生命体征；状态增强只在 24 h 的 Clinical State And Treatment 和 Full Model 中使用。校准仅作用于冻结主网格的原状态模型。旧协议的 `probability_analysis` 和 `calibration_analysis` 字段保留为历史基线记录，不能用旧单任务入口覆盖扩展结果。

```bash
python scripts/specialty_expand.py --stage plan
python scripts/specialty_expand.py --stage train --workers 8
python scripts/specialty_expand.py --stage infer --workers 8
python scripts/specialty_expand.py --stage state --workers 8
python scripts/specialty_expand.py --stage calibrate
python scripts/specialty_expand.py --stage audit-maps
python scripts/specialty_expand.py --stage evaluate --workers 8
python scripts/specialty_expand.py --stage probability --workers 8
python scripts/specialty_expand.py --stage audit-probabilities
python scripts/specialty_expand.py --stage validate
python scripts/specialty_expand.py --stage report
python scripts/specialty_expand.py --stage promote
```

计划、拟合和校准在 `outputs/.specialty_expansion_staging/` 中落盘；验证通过后才覆盖正式专项表。训练、推理、统计各阶段独立，失败后已完成配置按 SHA 和身份续跑。扩展实验仍只使用 24 h，其余主网格窗口保持 3/6/12/18/24 h。正式结果见 `outputs/specialty_expansion_report.md`。

## 结果

- `outputs/exp1/model_metrics.csv.gz`、`gain_metrics.csv.gz`：逐配置×输入组指标和配对增益。
- `outputs/exp2/`：固定测试集匹配、平衡、入院情境、诊断录入扩展及独立状态增强结果。24 h 五任务×五算法的最新生命体征对照共 250 个增强模型，其中 20 个沿用经过核验的原拟合；主模型网格仍为 2,500 个组拟合。
- `outputs/exp3/`：内部来源分解与跨医院转移变化。
- `outputs/exp4/`：年龄分组及年龄差转移。
- `outputs/exp5/`：逐医院表现、反转比例，以及五任务×五算法 24 h 专项概率误差与源验证集校准。
- `outputs/models/`：本地模型、预处理器、完整内部和外部患者概率与来源 manifest；不推送原始数据或患者级产物。

所有结果保留完整计算精度，单类别 AUROC 记为不可评估，Brier 可独立计算。五个种子是重复拟合，不是五倍独立患者。现行论文图件、双语图注、正式术语表及各面板直接绘图数据见 `fig/`；历史冻结 `outputs/` 中的旧字段仅在绘图读取边界映射，不修改历史结果。
