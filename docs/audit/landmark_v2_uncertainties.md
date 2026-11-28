# 正式截点实验：证据、规则与未确定事项

本文件区分已由正式运行核实的字段事实、操作规则和仍无法从原始记录证实的临床语义。正式结果已通过 `outputs/validation_report.json` 核验；代理字段仍不能写成精确临床事件时间。

## 1. 队列与索引住院

- MIMIC-IV 2.2：`icustays.intime/outtime` 为 ICU 时间戳，按 `patients.anchor_age + (ICU 入科年份 − anchor_year)` 计算入科年龄并用于成人筛选与年龄分层。原始首住院数据有 13,459 人与 `anchor_age` 相差至少 1 岁，2,519 人跨越本轮四年龄层边界；此修正未改变成人总人数。按 `subject_id` 的 `intime` 升序选首次 ICU 住院。原代码先筛 `LOS>=12h`，共 49,020 人；按首次成人住院和 `outtime>截点` 粗筛后，3/6/12/18/24 h 分别为 50,769/50,446/49,020/45,636/40,166 人。这些是**死亡时间排除前的审计人数**，不能当正式样本数。最终 3/6/12/18/24 h 风险集为 50,641/50,264/48,865/45,442/40,016 人。
- eICU-CRD 2.0：`patient.unitvisitnumber` 和 `patientunitstayid` 存在，但没有跨住院的完整绝对 ICU 入科时间。原代码按数值 stay ID 选首次；原始表 139,367 名患者中，12,648 人在「最小 stay ID」与「最小 unitvisitnumber、stay ID 破平」下选择不同住院。本轮采用后者，并在年龄、出科时间筛选前确定索引住院。它是**可复现的访次规则**，但不能证明跨不同 health-system 住院的真实时间先后。
- eICU 原 12 h 队列 130,416 人；按旧索引规则仅用 `unitdischargeoffset>截点` 粗筛得到 3/6/12/18/24 h 为 134,605/131,021/123,764/112,355/94,851 人。这些不是新访次索引下的正式人数。最终 3/6/12/18/24 h 风险集为 135,045/132,546/125,969/114,276/96,447 人；各任务可确定结局数见 `outputs/endpoint_eligibility.csv`。

## 2. 预测输入的可获得时间

| 来源 | 原始字段事实 | 本轮规则 | 仍需注意 |
|---|---|---|---|
| MIMIC 生命体征、检验 | 同时有 `charttime` 与 `storetime` | 测量在 ICU 入科后，且 `max(charttime,storetime)<截点`；缺 `storetime` 的记录不作为已证实可用输入 | 入库时间是数据库记录时间，不能证明医生实际阅读时间。抽样 100 个旧缓存 shard 中，生命体征 438,108 行有 717 行缺 `storetime`；检验 47,451 行有 168 行缺失；中位入库延迟分别约 20 和 55 分钟。抽样比例不能代替全量比例。 |
| MIMIC 输入、操作 | `starttime` 与 `storetime` | 两者均在截点前才作为治疗输入；解析允许整秒和小数秒混合格式 | 仍不能证明实际床旁执行时间等于录入时间。操作缓存抽样 1,550 行中有 271 行小数秒入库时间被旧默认解析漏掉；本轮已修正；共同住院的全量特征变化人数见 `outputs/feature_impact.csv`。 |
| MIMIC 处方 | `prescriptions.starttime`；`poe.ordertime` 可通过 `poe_id` 关联 | 两者均在截点前才计入医嘱或抗生素输入 | 对正式 3 h 风险集对应住院的 4,784,714 条原始处方逐行核查：4,700,945 条（98.2492%）能关联到有效 POE 医嘱时间，60,816 条（1.2710%）缺 `poe_id`，另 22,953 条（0.4797%）有 ID 但未关联到时间。无法关联的记录不作为已验证可用输入。此覆盖率按住院内全部处方计算，不等于截点前处方的覆盖率；POE 时间表示医嘱录入，不等于给药时间。 |
| eICU 生命体征 | `vitalPeriodic.observationoffset`，无独立入库偏移 | 仅以观测偏移早于截点作为可验证的时间代理 | 无法验证实际录入延迟；不得声称有精确可用时间证据。 |
| eICU 检验 | `labresultoffset` 与 `labresultrevisedoffset` | 取两者较晚偏移，小于截点才用 | 修订偏移可能是结果更正而非初次可用时间；该保守规则可能排除原本已可用的初版结果。抽样 41,881 行中 77.1% 的修订偏移较晚。 |
| eICU 药物 | `drugorderoffset` 与 `drugstartoffset` | 医嘱与计划开始偏移均早于截点 | `medication` 表不证明药物实际给入。机械通气用药物名称代理尤其弱，仅列探索性外部结果。 |

整次住院 SOFA、最终诊断及其派生合并症已从正式模型输入中移除。eICU 截点前诊断扩展分析只依据 `diagnosisoffset` / `admitdxenteredoffset`；「未录入」不解释为「没有疾病」。

## 3. 结局可确定性

- MIMIC 住院死亡使用 `admissions.deathtime` 的时间戳和 `hospital_expire_flag`。`patients.dod` 只有日期精度，不用于小时级 ICU 死亡判断。首次成人 ICU 住院中，住院死亡标记为 1 但缺 `deathtime` 的记录有 6 条；另有 14 条 `deathtime` 在 ICU 入科前、328 条在住院出科后：前者在相应截点前不进入风险集，后者的死亡结局记未知；另有 1,695 条死亡发生在 ICU 出科后但住院结束前，属于可能的住院死亡而非 ICU 死亡，不能伪装为精确 ICU 死亡时刻。
- eICU 有 `unitdischargestatus`、`hospitaldischargestatus` 和出科偏移；随机读取前 100,000 行，ICU 出科状态缺 21 行、医院出科状态缺 647 行。死亡日期并非独立时间戳，因此用状态加出科偏移定义截点后的死亡，缺失状态保留未知。
- AKI：最后一个截点前可用肌酐作基线，48 小时内升高至少 0.3 mg/dL 或达到 1.5 倍。缺基线或缺后续肌酐时未知；只有住院出科时间覆盖完整 48 小时预后窗且至少有一次截点后肌酐时才判为阴性；未覆盖完整窗口、无基线或无截点后肌酐均保留未知。此规则避免把资料不足直接判为阴性，但出科后发生的 AKI 不可观察。
- Deterioration：MIMIC 使用 24 小时内 GCS 降低至少 3 分或 MAP 从截点前中位数不低于 70 降至低于 65 的操作性终点。它**不是脓毒症诊断**。eICU 只有 MAP 代理，跨库定义不一致，外部仅探索性报告。
- Escalation：MIMIC 使用未来 24 小时血管活性药或机械通气事件；eICU 目前用药物表名称代理，尚不能与 MIMIC 事件表等同。未观察完整预后窗且无事件时应保留未知。

## 4. 划分、复用和统计

- 已核查旧 5 窗口×5 任务×5 种子共 125 组：旧缓存均为同一批 49,020 人，统一登记与原随机划分的患者归属冲突数为 0。原患者按旧 49,020 人的固定随机排列保留五个种子的归属；新增患者由 `SHA256(version|seed|patient ID)` 与 0.7/0.8 阈值无标签分配。每任务先按可确定标签筛选，再引用同一登记，不重新洗牌。
- 新风险集、结局及可用时间变化会改变旧训练输入；旧 625 个配置的 2,500 组权重不能仅凭文件存在复用。正式核验结果为 2,500 个主模型及 20 个状态增强模型均重新拟合，旧权重复用 0；每组 `fit_id`、模型和预处理器 SHA 见 `outputs/model_registry.csv.gz`。
- 外部两项死亡为主分析；AKI、Deterioration、Escalation 完整保留探索性输出和不可评估原因。
- 医院基础资格采用 `n>=100、阳性>=5、阴性>=5`，另报各至少 50 的敏感性。该资格仅按人数和结局类别，不按增益方向选医院。

## 5. 字段语义的官方依据

- [MIMIC-IV labevents](https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html) 明确区分标本相关 `charttime` 与结果可用的 `storetime`；因此仅凭采样时间预测会产生提前使用检验结果的风险。
- [MIMIC-IV admissions](https://mimic.mit.edu/docs/iv/modules/hosp/admissions.html) 定义 `deathtime` 为院内死亡时间、`hospital_expire_flag` 为本次住院死亡标记；[patients](https://mimic.mit.edu/docs/iv/modules/hosp/patients.html) 的 `dod` 是日期，不用作小时级结局时间，且 89 岁以上的 `anchor_age` 被编码为 91。
- [eICU patient](https://eicu.mit.edu/eicutables/patient/) 说明 `unitVisitNumber` 是同一次住院内的 ICU 访次，而非跨所有住院的绝对时间顺序。这支持当前确定性索引规则，但不能证明它总是同一患者最早的历史 ICU 入院。
- [eICU lab](https://eicu.mit.edu/eicutables/lab/) 将 `labResultOffset` 定义为采样偏移、`labResultRevisedOffset` 定义为修订结果录入偏移。使用较晚者是保守的可用性代理。
- [eICU medication](https://eicu.mit.edu/eicutables/medication/) 明确说明药物表是医嘱，不保证实际给药；因此外部治疗和升阶变量只能按医嘱代理解释。

## 6. 正式核验与仍未确定的范围

- 正式验证报告记录 2,520/2,520 个模型、2,500/2,500 份外部预测，失败项 0；训练来源全部为本轮新拟合，外部概率全部由冻结模型重新推理。逐窗口风险集、任务事件与未知人数、患者划分变化、最新生命体征覆盖率分别见 `outputs/riskset_audit.csv`、`outputs/endpoint_eligibility.csv`、`outputs/split_impact.csv`、`outputs/exp2/state_control_coverage.csv`。
- 24 h MIMIC 的 ICU Death、Hospital Death、AKI、Deterioration、Escalation 未知数依次为 238、238、5,465、15,237、15,816；24 h eICU 对应为 5、948、60,462、82,291、40,820。未知值未作为阴性送入模型，不能把外部三项派生任务视为与 MIMIC 完全同定义。
- 全量 3 h 风险集住院内处方的 POE 时间关联率为 4,700,945/4,784,714（98.2492%），见 `outputs/prescription_poe_linkage_audit.json`。该分母涵盖住院内全部处方；**截点前候选处方的单独关联率尚未核实**，不能以 98.2492% 代替。各源表延迟入库的全量逐条分布也未单独统计；预测规则已保守使用可用时间。
- eICU 跨不同住院的绝对 ICU 入科先后、生命体征实际入库时刻、药物实际给入时刻，以及 MIMIC 医生实际阅读记录的时刻，均没有可验证的完整字段。当前索引与可用时间规则是可复现代理，不是这些临床事实的直接观测。
- MIMIC 日期精度的死亡记录和出科边界冲突在相应风险集或结局中按未知/排除处理；现有表给出每任务未知总数及原因类别，**没有对所有未知原因做互斥的逐类人数分解**。不能据此声称已查明每位未知患者的唯一原因。
- `outputs/data_source_manifest.json` 记录处理文件 SHA 和原始数据校验清单 SHA；`individual_archive_sha256_verified=false` 表示**未逐个重新计算全部原始压缩档案的 SHA**。处理数据、模型与患者预测的本轮文件 SHA 已在正式验证中逐项核对。
- 医院结果含基础与敏感性资格、实际分母和医院抽样区间；年龄结果区分患者汇集与逐医院口径。Brier 改善仅表示总体概率误差下降，不能自动解释为概率校准改善。完整数值与来源见 `docs/audit/landmark_v2_final_report.md` 及 `outputs/exp1`–`outputs/exp5`。

本文件说明证据边界；正式人数和结果以已核验的结果表、来源 manifest 与验证报告为准。
