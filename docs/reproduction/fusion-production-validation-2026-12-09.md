# 融合门控输入归一化正式集成与验证

用户已明确要求修改正式代码并从头训练100轮。实现只规范三路投影、池化后的门控描述，不规范用于加权求和的values，不强制等权，不同时调整优化器/损失/衰减。

## 代码与兼容

- `models/mssnet_paper.py`：GatedScaleFusion/MSSNetPaper的 `fusion_gate_norm` 可为 `none` 或 `layernorm`；逐路 `F.layer_norm` 不增加参数或state_dict键。
- `models/factory.py`：新模型默认layernorm；历史检查点缺少该字段时补none。revision1/2及DCI归一化语义不变。
- `options.py`、`train_interface.py`：CLI、架构保存和恢复配置贯通；显式冲突配置会被拒绝。普通推理入口通过factory自动恢复模式。
- 每轮验证日志新增 `validation_fusion_gate`，包含按记录加权的三路mean/min/max、记录数、最大权重>=.999的记录比例。正式全量命令统计整个fold9；若另设max_valid限制则仅统计对应子集。hook只在验证注册，退出/中断时finally移除；累计在设备上进行，末尾一次传回CPU，不增加逐批额外host同步。

## 实际验证

- mssnet完整测试126项通过；新增8项针对大F2门控梯度恢复、旧公式/隔离试验等价、配置roundtrip/resume、统计记录加权和中断清理的回归检查通过。
- 用真实best29、真实fold9 ECG8、完整 `[1,12,5000]` 输入，对比修改前源码载入权重与新factory缺省none：输出逐位相同。
- 同一个真实检查点改为layernorm，正式实现与修改前源码挂载原隔离规范化hook：输出逐位相同。
- 实际CPU新建epoch1，再从last续至epoch2，使用真实ClinicalBERT缓存、真实ECG，C8/D16、128点、2条记录/1批；layernorm配置和固定100轮调度正确保存/恢复，验证三路统计存在且记录数为2。
- 新检查点实际完成普通 `inference.py` 的2条记录软件推理检查；仅验证接口，不用这2条记录评价模型性能或调参。
- 原best29源文件SHA256未变；独立debugger复核通过。

证据：`runs/fusion-production-validation/verification.json`、`verify_actual.py`；独立审查：`docs/progress/fusion-production-review.md`。完整默认宽度的历史前向兼容在CPU验证；完整CUDA训练、长期稳定性、泛化和论文数值尚未实测。

训练及恢复命令见[100轮指令](门控修复后100轮训练.md)。按用户要求保留100轮目标，没有自动早停；依旧根据验证macroAUC保存best，数值异常保护不变。
