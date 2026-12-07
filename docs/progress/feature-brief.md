# MSS-Net 论文完整网络复现：范围草案

日期：2026-12-07。状态：用户已确认，代码实现、测试和独立审查已完成。

## 目标与来源

结合 docs/2026陈钰岭MICCAI.pdf、作者仓库 models/MSS-Net/ 和本项目 models/MSS_net.py，实现论文公开的完整网络机制。详细证据见 docs/reproduction/source-audit-2026-12-07.md。

## 建议范围

1. 新增独立论文模型，保留旧 MSS_net 及其检查点加载路径供对照。
2. 按公式 (1)–(4) 补齐 GRN、独立 AGSI、DCI 自适应残差门、softmax 多尺度加权融合。
3. 按第 3.4 节实现 PGFA：冻结 ClinicalBERT 编码类别描述，交叉注意力，LN(H+Q) 和分类器。提供先验生成脚本与标签顺序/模型来源校验；缺少真实先验时完整模式明确报错。
4. 接入当前 PTB-XL 训练/推理入口，区分新旧架构和检查点；增加公式 (5) 损失选项并记录假设。
5. 默认保持五类顺序 NORM, MI, STTC, CD, HYP 及官方 folds 1–8 / 9 / 10。
6. 使用 mssnet Conda 环境验证模块语义、前后向、检查点读写、有限真实 ECG 训练/推理；单独记录真实 ClinicalBERT 验证。
7. 提供中文说明：论文/源码/工程假设对照、命令、资源要求及验证边界。

## 不在本次默认范围

- 自动运行 100 epoch 全量训练或占用远程 GPU。
- 扩展到 CPSC2018、Shaoxing 或 PTB-XL 所有标签层级。
- 承诺取得论文 AUC/F1，或把合成文本嵌入的离线测试称为完整 PGFA 验证。
- 把新编写的诊断描述称为原作者未提供的原文。

## 验收

- 输入 [B,12,L]，输出 [B,K] 原始 logits。
- 频谱门、DCI 动态门、尺度 softmax 和 PGFA 可单独验证；退化行为、归一化轴、有限值和梯度正确。
- 缺先验、错误标签顺序/维度和无效配置必须明确报错。
- 旧模型接口与既有训练进度/中断恢复能力保持可用；新模型 checkpoint 可恢复。
- 分开报告离线测试、真实文本先验、真实 ECG 冒烟和完整实验指标。

## 已验证与未确定

作者 checkout 本地 HEAD 为 baefe264df0a45637b25d7cbe8fd64b8e6516707；只核查本地内容，未查询远端最新版本。
作者模型构造错误已在 mssnet 环境实测。当前 torch 为 2.15.0+cpu，CUDA 不可用，transformers 未安装；未发现 ClinicalBERT 缓存及作者的文本嵌入/生成脚本。
论文未充分披露 encoder 宽度/深度、频谱统计、alpha 粒度、文本编码规则和损失超参数。正式设计必须逐项给出选择及依据。

## 工作流

使用 feature-dev，多 agent 模式；architect/coder/reviewer 均从各自角色文件解析为 gpt-6.1-sol。
用户确认按已解释的方案开始实现；范围、设计、实现、测试和独立审查已完成。最终记录见 docs/reproduction/implementation-2026-12-07.md。
此前完成任务的 progress 文档已复制至 docs/archives/before-paper-reproduction-2026-12-07/。