# 论文图件与正文正式术语表 / Official Figure And Manuscript Terminology

本表是当前论文图件、图注和后续正文修订的唯一显示术语规范。图内标签采用下表大小写；正文完整英文句子按正常学术英语书写。内部配置键、冻结结果列名及数学运算符保持原样。

## 四组模型输入 / Model Input Groups

| 英文显示名 | 中文名称 | 含义 | 内部键 |
|---|---|---|---|
| Clinical State | 临床状态 | 临床状态表征 | `clinical_state` |
| Observation Process | 观察过程 | 测量、检查和记录的过程信息；不含临床测量数值本身 | `observation` |
| Clinical State And Treatment | 临床状态与治疗信息 | 临床状态及已记录治疗信息 | `clinical_state_treatment` |
| Full Model | 完整模型 | 临床状态、观察过程及已记录治疗信息 | `full_model` |

Treatment 在首次定义时写作 **Recorded Treatment Information（已记录治疗信息）**。

## 状态表征与研究设计 / State Representation And Study Design

| 图内英文 | 正文英文全称 | 中文 | 定义 |
|---|---|---|---|
| Initial State | Initial Clinical State Representation | 初始状态表征 | 人口统计学信息及观察窗口内首次可用的生理和实验室测量值；不代表入院时的真实状态。 |
| Enhanced State | Enhanced Clinical State Representation | 增强状态表征 | 在初始状态特征基础上，增加预测截点前最新可用的六项生命体征。 |
| Original Cohort | Original Cohort | 原始可评价测试队列 | 与任务、预测截点及种子对应的原始测试评价人群。 |
| Matched Cohort | Matched Cohort | 匹配后可评价测试队列 | 从对应原始测试人群构建的匹配评价人群。 |
| Prediction Landmark | Prediction Landmark | 预测截点 | 入 ICU 后进行预测的时点。 |
| Landmark Time (h) | Landmark Time (h) | 预测截点时间（小时） | 预测截点相对于入 ICU 的时间。 |
| Observation Window | Observation Window | 观察窗口 | 预测截点前用于汇集输入特征的时段。 |

方法部分的正式定义：The initial clinical state representation consists of demographic information and the first available physiological and laboratory measurements within each observation window. The enhanced clinical state representation additionally incorporates the latest available values of six vital signs before the prediction landmark.

## CRGD 与评价指标 / CRGD And Evaluation Metrics

| 英文显示名 | 缩写 | 中文名称 | 定义与方向 |
|---|---|---|---|
| Clinical Record Gain Decomposition | CRGD | 临床记录预测增益分解 | 按固定输入加入顺序评价增量预测价值。 |
| Combined Predictive Gain | CPG | 联合预测增益 | AUROC(Full Model) − AUROC(Clinical State)。 |
| Treatment Predictive Gain | TPG | 治疗信息预测增益 | AUROC(Clinical State And Treatment) − AUROC(Clinical State)。 |
| Observation Predictive Gain | OPG | 观察信息预测增益 | AUROC(Full Model) − AUROC(Clinical State And Treatment)。 |
| OPG State Change | — | OPG 状态变化 | Enhanced State OPG − Initial State OPG。 |
| OPG Transfer Change | — | OPG 转移变化 | External OPG − Internal OPG。 |
| OPG Age Gap | — | OPG 年龄差 | 最高龄组 OPG − 最年轻组 OPG。 |
| OPG Age Gap Change | — | OPG 年龄差变化 | External OPG Age Gap − Internal OPG Age Gap。 |
| OPG Reversal Rate | — | OPG 反转比例 | 内部正向 OPG 配置中外部转负的比例。 |
| Brier Score Difference | — | Brier 评分差值 | Full Model Brier Score − Clinical State And Treatment Brier Score；正值表示概率预测误差增加，负值表示减少。 |
| Absolute SMD | SMD | 绝对标准化均值差 | 匹配平衡指标。 |
| AUROC | AUROC | ROC 曲线下面积 | 判别能力指标。 |

**恒等式：** CPG = TPG + OPG。三个增益为同一评价人群上的有符号 AUROC 差值。CRGD 不表示独立的因果贡献；Brier Score Difference 是概率预测误差对照，不称为 Calibration Error。

## 核心概念与轴标签 / Core Concepts And Axis Labels

| 英文 | 中文 | 使用边界 |
|---|---|---|
| Clinical State Representation | 临床状态表征 | 明确指模型输入的状态特征；Clinical State 为输入组显示名。 |
| Observation Process Information | 观察过程信息 | 与实际生理测量数值区分。 |
| Predictive Gain | 预测增益 | 指 AUROC 差值，不解释为因果效应。 |
| Discrimination | 判别能力 | 与概率预测误差区分。 |
| Probability Error | 概率预测误差 | 与概率校准区分。 |
| Calibration | 概率校准 | 指概率映射与可靠性，不作为 Brier Score Difference 的别名。 |
| Transferability | 可迁移性 | 内部与外部环境的表现对照。 |
| Population Heterogeneity | 人群异质性 | 人群分层中的表现差异。 |
| Internal Evaluation | 内部评价 | MIMIC-IV (Internal)。 |
| External Evaluation | 外部评价 | eICU-CRD (External)。 |
| Source Validation Set | 源验证集 | 仅用于拟合源校准映射。 |
| Outcome | 预测结局 | 五项任务的类别轴。 |
| Algorithm | 算法 | 五类学习算法的类别轴。 |
| Age Group | 年龄组 | 年龄分层轴。 |
| Covariate | 协变量 | 匹配平衡图的类别轴。 |
| Predicted Risk | 预测风险 | 可靠性曲线横轴。 |
| Observed Event Rate | 实际事件发生率 | 可靠性曲线各分箱的纵轴。 |

## 任务与算法 / Outcomes And Algorithms

| 顺序 | 任务英文 | 中文 |
|---|---|---|
| 1 | ICU Death | ICU 内死亡 |
| 2 | Hospital Death | 住院死亡 |
| 3 | AKI | 急性肾损伤 |
| 4 | Deterioration | 临床恶化 |
| 5 | Escalation | 治疗升级 |

| 顺序 | 图内缩写或名称 | 首次正文全称 | 中文 |
|---|---|---|---|
| 1 | LR | Logistic Regression (LR) | 逻辑回归 |
| 2 | RF | Random Forest (RF) | 随机森林 |
| 3 | XGBoost | Extreme Gradient Boosting (XGBoost) | 极端梯度提升 |
| 4 | LightGBM | Light Gradient Boosting Machine (LightGBM) | 轻量级梯度提升机 |
| 5 | MLP | Multilayer Perceptron (MLP) | 多层感知机 |

## 主图正式标题 / Main Figure Titles

| 图号 | 英文标题 | 中文标题 |
|---|---|---|
| Fig. 1 | Predictive Value Of Observation Information | 观察信息的预测价值 |
| Fig. 2 | Observation Gain Under Matching And State Enhancement | 匹配与状态增强下的观察信息增益 |
| Fig. 3 | Gain Decomposition And Transferability | 预测增益分解与可迁移性 |
| Fig. 4 | Population Heterogeneity In Observation Gain | 观察信息增益的人群异质性 |
| Fig. 5 | Discrimination And Probability Error | 判别能力与概率预测误差 |

补充图标题及其中文译名以 [`captions.md`](captions.md) 中的 S1–S7 图注为准。五任务和五算法始终遵循上表顺序。
