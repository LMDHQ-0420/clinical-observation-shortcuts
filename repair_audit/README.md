# 五任务专项发布后的工程收尾

本轮只修复入口、复用判断和只读验收。被验收的科研发布版本是提交 `7b77e89d0689791cbfe94e8076e3601f1b346653`；首次扩展前的不可变来源提交是 `f00feff3801f1a14e46fcb87fd238392848d5a51`。首次来源有 10 条状态对照和 20 个校准映射，现发布范围为 125 条对照和 250 个映射。历史一致性始终按原来源提交中的完整配置键、指标和映射 SHA 比较。

## 命令

在仓库 `code/` 目录中执行：

```bash
python scripts/repair_closeout.py --stage validate-published --published-root outputs --audit-dir repair_audit/local
python scripts/repair_closeout.py --stage resume-check --published-root outputs --audit-dir repair_audit/local
```

两个阶段只读取指定发布根中的冻结 `analysis_protocol.json`、正式发布清单、模型登记表、来源清单、实际模型／预处理器／预测和校准映射。报告只写入独立的审计目录。当前工作配置与冻结协议是否相同会单独报告，不会取代冻结协议。`resume-check` 在来源核验通过后报告增强模型和映射的可复用数，不启动训练、推理、校准拟合或统计重算。

旧 `run_formal.py` 在首次副作用前检查目标冻结协议与发布身份；CLI、`evaluate()`、包装脚本和旧模块公开写入函数均不能把单任务状态或校准／概率表写入当前专项。旧入口对其他未发布的隔离工作目录仍可执行其合法阶段。对已发布版本重复执行 `specialty_expand.py --stage promote` 会先验收正式目录，然后返回 `already_published`；其间不创建 staging 日志或移动文件。

首次扩展仍按 staging 计划执行，历史 10／20 来源从原提交核验。同版本续跑从正式映射索引的完整任务、算法、时点、种子、输入组路径解析映射，并核对 SHA、风险模型 fit_id、预处理器、源身份和方法。发布后验收使用上述独立入口，不把已移动的 staging 当作正式数据根。

本地 `repair_audit/local/` 存放修复前后逐文件 SHA 清单和完整验收日志，不提交模型路径明细。公开的收尾摘要和测试报告另存于本目录。
