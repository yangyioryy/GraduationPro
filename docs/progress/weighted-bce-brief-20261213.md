# 温和正例加权 BCE 实验范围（2026-12-13）

用户已授权实现下一项模型改进、验证并交付可直接在服务器整夜训练的命令；无需再次确认。当前 value-LN fold10 AUC/AP/F1=90.873/78.424/69.493%，相比 ResNet 主要不足在 HYP/CD/NORM，而 MI/STTC 较好。缺乏唯一根因证据。

范围：保持已有 value-LN 架构、morphology residual scale=1、BCE、Adam3e-4/wd0、batch8、seed1234、fold1–8/9、现有预处理与100轮调度不变，只添加 opt-in 的训练折频率正例权重（建议 power=0.5、权重上限3）。power=0 保持原始 BCE 精确行为。实际权重、计算来源和参数随 loss_config 保存；续训恢复保存的权重，不重新计算。旧 checkpoint 与显式冲突应被安全处理。推理遵守保存 loss 配置；加权 BCE 的 raw sigmoid 会产生不同决策倾向，不能宣称已校准患病概率。禁止根据测试集找权重或阈值。

交付：实现+有意义的公式/梯度/泄漏边界/兼容恢复测试；真实5000点 reduced-width CPU fresh/resume/inference 检查；fullwidth finite backward；旧 checkpoint 输出回归；中文服务器说明和可直接执行的 Bash 脚本（tmux、CUDA预检、全量无截断、新目录拒绝覆盖、日志、早停、显式resume）。不启动服务器训练。优先一组30轮上限，保留早停；预计与前次每轮约11分钟相近，不能保证耗时或性能。

可选项必须显式启用，不覆盖此前实验目录。不顺便加入残差缩放、dropout、加权采样、阈值拟合或新预处理。现有不相关未提交文件保留。
