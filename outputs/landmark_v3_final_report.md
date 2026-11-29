# Landmark v3 正式修复、补训与结果报告

协议：`landmark-v3-20261129`；分析身份：`paired-gain-bootstrap-v3`；源库 MIMIC-IV 2.2，外部库 eICU-CRD 2.0。任务显示名统一为 ICU Death、Hospital Death、AKI、Deterioration、Escalation；输入组为 Clinical State、Observation、Clinical State + Treatment、Full Model。Observation Gain 定义为 Full Model AUROC 减 Clinical State + Treatment AUROC。以下新旧比较均为描述性，因为字段、部分标签和可评价集合已变。

## 1. 修复与证据

- **胸片**：本机官方 `d_items` 核实 221214 为 CT scan（procedureevents），227680 为 Restraint Location_V2（chartevents）；225459、229581 才是 procedureevents 的胸片候选。24 h MIMIC 旧胸片标志非零 267 人，正确操作来源且截点前可用为 15,426 人。eICU 缺少可核验的对应影像事件，两项胸片字段保留在 MIMIC 审计，退出跨库共同输入。
- **血培养**：90109 不在本机 MIMIC-IV 2.2 `d_labitems`。微生物血标本事件 24 h 风险集中采样记录覆盖 8,636 人，但按来源可用时间筛选仅 152 人；培养结果不能反推采样时已经可用。eICU 无可比共同标本事件，原特征退出正式输入。
- **肌钙蛋白**：改用实际字典中的 Troponin I 51002 和 Troponin T 51003，删去不存在的 52598，并更新 eICU 名称匹配。24 h MIMIC 非零人数 0→7,792；eICU 30,301→24,320。
- **通气和药物**：MIMIC 有创通气使用 225792，不把 225794 无创通气并入；eICU 改用治疗与明确气道记录，不再按药名含 `ventilat` 推断。MIMIC 升压药使用正给药量、eICU 使用正输注速率；药物医嘱计数明确为药物记录/医嘱，不称全部临床医嘱。24 h eICU 有创支持标志 0→23,998 人，升压药 7,770→13,610 人。跨库记录体系仍有差异，Escalation 外部只作探索性代理。
- **观察次数**：六项生命体征和指定检验改为“有效临床概念×测量时刻”计数；同概念同刻重复及有创/无创血压通道合并，部分缺失不凑齐六项，非数值不计，严格使用截点前已可用信息。eICU 自动监护采样频率差异不做任意缩放。24 h MIMIC/eICU 的生命体征计数在共同住院中分别有 19,535/95,136 人改变。
- **Deterioration**：完整且同刻的 GCS 评估事件逐次核查，15→9→15 可识别窗口内下降；缺项、非法值、跨长时间拼接或无法评分不作为低分。MAP 分支、24 h 随访、阳性/阴性/未知逻辑重建。eICU 为 MAP-only 探索性代理，不称脓毒症或完整 SOFA。
- **Escalation**：同支持治疗的重叠及间隔不超过 60 分钟记录合并为 episode；续袋、调速不自动算新启动；真正新增支持类别、停用后重启和跨入科边界按协议处理，随访/来源不足保留未知。MIMIC 24 h 阳性 7,088→3,591。
- **队列、缓存与身份**：raw→事件缓存→处理表可独立运行；缓存需校验来源、字典、选取 ID、schema 和内容 SHA。原始文件只读；冻结患者×种子 split 登记 253,205 行，旧新共同患者划分冲突 0。拟合、内部/外部预测、评价、统计身份分离。完整字段契约共 95 行；共同 Full Model 为 47 列，状态增强 53 列。

字段逐项的原始表、编号/名称、单位、合法值、去重、可用时间、缺失/零值/未知意义及跨库决定见 `outputs/feature_contract.csv`；字典 SHA 见 `outputs/field_dictionary_identity.json`；真实来源计数见 `outputs/source_error_audit.csv`。协议与 `outputs/analysis_protocol.json` 字节一致。

## 2. 24 h 结局影响

下表“已知/阳性/未知”为新定义；括号内为旧版阳性与旧版未知。完整五窗口明细见 `outputs/repair_data_impact.csv` 和 `outputs/endpoint_eligibility.csv`。

| 数据库 | 任务 | 风险集 | 已知 | 阳性（旧） | 未知（旧） |
|---|---|---:|---:|---:|---:|
| MIMIC | ICU Death | 40,016 | 39,778 | 2,347（2,347） | 238（238） |
| MIMIC | Hospital Death | 40,016 | 39,778 | 3,662（3,662） | 238（238） |
| MIMIC | AKI | 40,016 | 34,550 | 5,669（5,670） | 5,466（5,465） |
| MIMIC | Deterioration | 40,016 | 20,332 | 12,156（12,442） | 19,684（15,237） |
| MIMIC | Escalation | 40,016 | 23,803 | 3,591（7,088） | 16,213（15,816） |
| eICU | ICU Death | 96,447 | 96,442 | 5,362（5,362） | 5（5） |
| eICU | Hospital Death | 96,447 | 95,499 | 9,046（9,046） | 948（948） |
| eICU | AKI | 96,447 | 35,985 | 9,654（9,654） | 60,462（60,462） |
| eICU | Deterioration | 96,447 | 62,832 | 30,470（7,223） | 33,615（82,291） |
| eICU | Escalation | 96,447 | 55,827 | 4,070（1,541） | 40,620（40,820） |

eICU 24 h 已知覆盖率：ICU Death 约 100%、Hospital Death 99.0%、AKI 37.3%、Deterioration 65.1%、Escalation 57.9%。后三项定义和覆盖变化明显，不与旧版当作同一临床终点做净性能比较。未知原因按优先级互斥计数，见 `outputs/unknown_reason_summary.csv`。AKI 是现有研究代理定义，并不等同完整临床诊断标准。

## 3. 执行与匹配

逐配置计划 `outputs/retrain_plan.csv.gz` 有 2,520 个唯一键：主网格 2,500、状态增强 20。训练/验证输入与特征和部分标签实际改变，因此 2,520 个均新拟合；保留旧拟合 0；2,500 个主网格冻结模型重做 eICU 推理；仅统计重算而无新拟合的配置 0。另有 20 个源验证集逻辑校准映射，独立于主模型拟合。新模型及转换器、内部和外部预测均有 SHA 与身份清单；数据处理与缓存来源见 `outputs/data_source_manifest.json` 和本地 `data/processed/raw_rebuild_manifest.json`。

125 个任务×窗口×种子最终标签可评价匹配人群中，24 组在标签过滤后按固定规则重配；107 组最终最大绝对 SMD ≤0.1，18 组不达标，对应 90 个算法比较标为不可评价，未调阈值或填零。各任务通过数：ICU Death 24/25、Hospital Death 24/25、AKI 22/25、Deterioration 15/25、Escalation 22/25。基础与最终配对人数、事件、保留率、协变量 SMD 和缺失覆盖在 `outputs/exp2/matched_task_balance.csv.gz` 及 `matched_task_balance_covariates.csv.gz`。

## 4. Exp1–Exp5 新结果

**Exp1 内部 24 h Observation Gain，五种子描述性均值**：

| 任务 | 算法 | 旧版 | 新版 | 差值 |
|---|---|---:|---:|---:|
| ICU Death | LR | 0.04600 | 0.05251 | +0.00651 |
| ICU Death | LightGBM | 0.04586 | 0.05820 | +0.01234 |
| Hospital Death | LR | 0.02985 | 0.03497 | +0.00512 |
| Hospital Death | LightGBM | 0.02642 | 0.03378 | +0.00736 |

125 个任务×算法×窗口配置的内部五种子均值本轮均为正，旧版 120 个为正。五种子内部测试患者不同，不能把五个种子当作五倍独立患者或平均其区间端点。主区间在逐种子文件 `outputs/exp1/gain_metrics.csv.gz` 中按同患者 2,000 次抽样；例如 seed 42 的 ICU Death LR 为 0.04484 [0.03216, 0.05692]、LightGBM 为 0.05387 [0.03939, 0.06735]。治疗增益、组合增益及加和恒等式也在同表。

**Exp2 最终匹配与状态增强**：24 h 两项死亡结局、LR/LightGBM 的五种子最终匹配组全部平衡合格。匹配 Observation Gain 均值依次为 ICU Death LR 0.05048、LightGBM 0.06172；Hospital Death LR 0.03244、LightGBM 0.03677。主要配对区间按匹配对 2,000 次同步抽样，逐种子存于 `outputs/exp2/matched_contrasts.csv.gz`。Hospital Death 状态增强后，LightGBM 观察增益 0.03378→0.02501，LR 0.03497→0.03185；五种子增益变化分别 −0.00877、−0.00313，旧版为 −0.00852、−0.00257。两算法五个种子的点变化均为负，各有 3/5 个种子的配对区间完全低于零。这是预测关联变化，不能解释为因果效应被解释的比例。截点前录入诊断/入院情境扩展见 `outputs/exp2/diagnosis_metrics.csv.gz` 和 `context_metrics.csv.gz`，诊断类别允许重叠。

**Exp3 同配置、同权重内部—外部转移**：

| 任务 | 旧版外减内 | 新版外减内 | 新版 95% 医院区间 |
|---|---:|---:|---:|
| ICU Death | −0.01593 | −0.03404 | [−0.03947, −0.02839] |
| Hospital Death | −0.01257 | −0.03005 | [−0.03405, −0.02589] |
| AKI（探索性） | −0.00965 | −0.02461 | [−0.02813, −0.02101] |
| Deterioration（探索性） | −0.00246 | −0.03262 | [−0.03599, −0.02944] |
| Escalation（探索性） | +0.00258 | −0.02477 | [−0.02996, −0.01976] |

先在同算法×窗口×种子×医院上配对外减内，再跨种子、配置、医院等权汇总；区间以医院为单位抽样 5,000 次。旧新差不能单独归因于某个字段。

**Exp4 年龄差转移**：定义 `>80` 岁与 `<45` 岁的 Observation Gain 差，外部汇集减内部、五种子描述性均值。24 h ICU Death：LR 旧 −0.05793→新 −0.05390，LightGBM 旧 −0.08013→新 −0.09692；Hospital Death：LR 旧 −0.03993→新 −0.00198，LightGBM 旧 −0.06104→新 −0.07615。外部患者汇集、逐医院及人数/事件/可评价医院数分开保存在 `outputs/exp4/`；不把此差解释为年龄的因果效应，也不把患者汇集等同医院等权。

**Exp5 医院效应与反转**：基础资格至少 100 人且阳性/阴性各至少 5 人；敏感性资格两类各至少 50 人。医院等权、全部算法与窗口的 Observation Gain：ICU Death 旧 +0.01362→新 +0.01010，95% 医院区间 [+0.00451,+0.01551]；Hospital Death 旧 +0.00680→新 −0.00245，区间 [−0.00663,+0.00192]。新定义下 AKI −0.00870、Deterioration −0.00806、Escalation −0.00148，均仅作探索性描述。内部增益为正的医院×算法×窗口配置中，ICU Death 外部点估计反转 1,502/3,640（旧 1,360/3,640），Hospital Death 1,807/3,980（旧 1,639/3,980）。这是配置比例，不是医院比例；逐院多重比较未校正。

24 h Hospital Death LR/LightGBM 子分析的 148 家合格医院中，观察增益五种子医院等权为 LR 0.00665 [−0.00286,0.01644]、LightGBM 0.03067 [0.02424,0.03737]；与全部算法×窗口总表范围不同。逐医院负向点估计为 LR 61/148、LightGBM 25/148；未校正的患者区间完全低于零分别为 14/148、2/148。原始概率的 Full Model 相对 Clinical State + Treatment 的 Brier 改善为 LR +0.08884、LightGBM +0.05241，但校准后为 LR −0.00410、LightGBM −0.00183（医院等权）；原始 Brier 差不能直接当成更可靠的绝对风险。

**概率校准**：20 个 Hospital Death、24 h、LR/LightGBM、两输入组×五种子映射均仅用源验证集拟合；LightGBM 的该验证集也用于早停。外部 148 家合格医院等权下，Full Model 原始→源校准 Brier：LR 0.09660→0.08577，LightGBM 0.08922→0.08202；源验证集事件率常数基线 0.08327。LightGBM 校准后略低于常数基线，LR 仍高于它；AUROC 不变。校准截距/斜率诊断仍偏离理想值，绝对风险可靠性不能只凭 Brier 下降断言。eICU 标签只用于评价和校准诊断，不用于拟合映射。完整映射、指标及可靠性分箱见 `outputs/exp5/calibration_maps.csv.gz`、`calibration_metrics.csv.gz`、`calibration_bins.csv.gz`、`calibration_summary.csv.gz`。

## 5. 验收、来源与发布

验收状态 `complete`：2,520/2,520 个模型（全部 `new_fit`）、2,500/2,500 份外部预测（全部 `frozen_model_inference`），失败清单为空；45/45 个测试通过，`git diff --check` 通过。正式替换 53 项产物，协议副本 SHA 一致；本轮前后图件快照一致。初次验收因 `atomic_csv` 导入位置出现脚本异常，修复后完整重跑并通过；该异常没有改变模型或统计结果。

原始输入、字典、处理表、事件缓存、拟合权重、转换器、预测及校准映射均以 SHA 和身份核验。`fig/` 在本轮开始时有 30 个已跟踪文件与公开提交的旧 129 项清单不一致，另有 6 项旧清单缺失/瞬时文件；本轮起始已跟踪 `fig/` SHA 快照与结束时逐项一致，未运行绘图、未修改或提交图件。历史差异记录为 `outputs/fig_history_audit.json`，没有改写旧清单制造一致。

| 交付物 | 主键/用途 |
|---|---|
| `outputs/feature_contract.csv` | 每字段；语义、来源、单位、时点、零/缺失/未知、跨库对应 |
| `outputs/repair_data_impact.csv` | 数据集×窗口×字段/任务；旧新覆盖与标签影响 |
| `outputs/retrain_plan.csv.gz` | 任务×算法×窗口×种子×状态表征×输入组；2,520 配置身份与状态 |
| `outputs/exp1/gain_metrics.csv.gz` | 任务×算法×窗口×种子；内部增益和主要区间 |
| `outputs/exp2/matched_task_balance.csv.gz` | 任务×窗口×种子；125 组最终平衡 |
| `outputs/exp2/matched_task_balance_covariates.csv.gz` | 上述键×阶段×协变量；SMD/缺失 |
| `outputs/exp2/state_control_contrasts.csv.gz` | 算法×种子；状态增强配对区间 |
| `outputs/exp3/transfer_summary.csv.gz` | 任务；同权重跨医院转移及医院区间 |
| `outputs/exp3/transfer_components.csv.gz` | 任务×算法×窗口×种子×医院；可绘图的同配置转移明细，亦收录于公开 ZIP |
| `outputs/exp4/age_transfer_summary.csv.gz` | 任务×算法×窗口×环境×医院；年龄差转移 |
| `outputs/exp5/hospital_summary.csv.gz` | 任务×资格规则；医院等权效应与区间 |
| `outputs/exp5/calibration_summary.csv.gz` | 数据集×算法×输入组×范围×概率版本；校准汇总 |
| `outputs/validation_report.json` | 验收状态与失败清单 |
| `outputs/data_source_manifest.json` | 原始/字典/缓存/处理产物 SHA 来源 |
| `outputs/landmark_v3_public_evidence.zip` | 代码、协议、非患者字典摘录、合成测试及安全汇总；逐文件校验清单 |

完整患者级概率、真实键、完整匹配对、模型权重与转换器只保留本机 `outputs/models/tabular/`、`outputs/calibration/`、`data/processed/`，不进 ZIP 或远端。正式运行日志在本机 `logs/landmark_v3_*`；阶段事件在 `outputs/run_log.jsonl`。最新论文与后续绘图应读取本协议、本轮正式 outputs 和最终远端 `main` 提交（具体 SHA 以发布核验及本次对话交付为准），旧版汇总仅供旧新对照，不能混入新正式表。
