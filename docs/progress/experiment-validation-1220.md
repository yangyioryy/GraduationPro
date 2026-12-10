# EXP1220 本地验证记录

本次实现三项可区分的实验：ResNet1D18+BCE、现有公式版 MSS-Net 的主干 Dropout 0.2、现有公式版 MSS-Net 的规范化 DCI 旁路。后者 Dropout 保持 0，与已有 `paper-dci-ln-40ep` 对照。没有执行服务器训练，没有得出哪组泛化更好的结论。

## 自动化检查

- 修改前全套：145 passed，CPU 19.65 秒。
- 修改后全套：164 passed，含新增 19 个回归用例；由实现者执行。覆盖基线真实长度前向/反向和严格检查点恢复、Dropout 位置/随机性/eval 行为、旁路归一化/不执行的模块/梯度、旧字段迁移、全局 Dropout 保留和显式续训冲突。
- Bash 启动器通过语法检查，三个 fresh 模式 dry-run 输出重新送入当前 Python CLI 解析，确认 samples5000、batch8、LR3e-4、epoch上限30、scheduler horizon100、CUDA设备及各模式的架构/损失参数。
- 另用真实 Git Bash 调用无训练的参数记录程序，验证 fresh/resume 实际传参；恢复只传一次 checkpoint，不重新注入 epoch/batch/prior。验证非空目录、越界名称、额外参数和不属于目标目录的 checkpoint 均被拒绝，旧文件保留。
- 独立审查记录：`docs/progress/experiment-review-1220.md`。

## 实际 ECG / 实际入口检查

使用本地 `mssnet` Conda Python、CPU、真实 PTB-XL 波形和已验证的真实 ClinicalBERT 先验；每组 4 条训练、4 条验证，保留完整 5000 点，batch2，缩小主干 width8（MSS-Net fusion16/heads2）。每组均通过：

1. `train_interface.py` 从头跑 epoch1、保存 best/last。
2. 同入口用 last 恢复到 epoch2，恢复架构、优化器和 100 轮调度配置，日志只包含完成的 epoch1、epoch2。
3. `inference.py` 自动重建 last，输出 2 条测试记录 CSV/JSON。此处仅验证推理接口；没有用这些记录筛选超参数。

| 模式 | 新建训练进程 | 恢复训练进程 | 推理进程 |
|---|---:|---:|---:|
| ResNet1D18+BCE | 14.25 秒 | 13.58 秒 | 11.57 秒 |
| MSS-Net 主干 Dropout 0.2 | 20.47 秒 | 14.48 秒 | 10.89 秒 |
| MSS-Net DCI bypass，Dropout 0 | 19.61 秒 | 14.42 秒 | 10.78 秒 |

这些包含解释器启动、数据准备时间，不能推算服务器训练速度。原始命令脚本及日志位于 Git 忽略的 `runs/experiment-1220-local/`，汇总为 `cli_verification.json`。第一次汇总脚本在全部入口检查后因自身缺少根目录 import path 中断；补上 import path 后独立完成历史比对，未因此重复或修改训练结果。

## 历史模型兼容

从修改前提交 `effc5a9` 加载 `runs/paper-dci-ln-40ep/best.pt`，保存两条真实 fold9 ECG 的原始 logits。修改后以同一检查点、同一完整宽度 C64/D128、同一 5000 点输入重建推理，逐位相等。检查点 SHA256 前后相同。独立审查还检查了 revision1/2、历史 global dropout=0/0.15 下的默认训练输出及 RNG 一致性。

## 完成边界

本地验证确认程序能正确执行、保存和恢复，也确认默认旧行为不变。仍需要服务器完成全宽度 batch8 的 CUDA 一批 smoke（核实显存/内核）和完整训练/验证曲线；本机 CPU 检查不证明 GPU 无错误、不会过拟合或达到论文性能。服务器具体操作见 `docs/server-experiments-1220.md`。
