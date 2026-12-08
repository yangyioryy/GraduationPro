# Warmup 与余弦调度验证（2026-12-08）

已按用户要求增加作者公开训练代码中的调度方案：3 轮 LinearLR，start_factor=0.01，然后 CosineAnnealingLR，最低学习率 1e-6。Adam、基础学习率 0.001、weight decay 0.1、模型结构和损失保持不变。这些调度细节来自作者代码，不是论文正文逐项公开的参数。

`--preset paper` 的新训练默认使用 `warmup_cosine`，原 legacy 默认仍为 step。旧 none/step 检查点按原配置恢复，不会被静默改成新调度。

## 试跑和续训

`--epochs 5 --schedule-epochs 100` 表示本次训练到第 5 轮停止，但按完整 100 轮的学习率计划运行。前几轮实际使用的学习率为：

| Epoch | 本轮学习率 | 下轮学习率 |
|---|---:|---:|
| 1 | 0.00001000 | 0.00034000 |
| 2 | 0.00034000 | 0.00067000 |
| 3 | 0.00067000 | 0.00100000 |
| 4 | 0.00100000 | 0.0009997380 |
| 5 | 0.0009997380 | 0.0009989525 |

`learning_rate` 现在记录本轮实际值，`next_learning_rate` 记录步进后的下轮值，控制台也会显示两者。第 100 轮结束后学习率达到 1e-6。

续训时保存的模型、优化器、调度器状态和完整调度参数一起恢复。不会重启 warmup，也不会因为将 `--epochs` 从 5 改成 100 就重新计算余弦周期。显式冲突的周期、warmup、最低学习率或调度类型会报错；目标 epochs 不能超过保存的周期。完整命令见 [训练指令](全量训练复现指令.md)。

## 已完成验证

- 全部 **94 项测试通过**，包括 100 轮学习率序列、warmup 前后边界、余弦阶段恢复、epoch 内中断恢复、旧 none/step 恢复和非法参数拒绝。
- 使用本机 mssnet CPU 环境、8 条真实训练记录、8 条验证记录，C8/D16、257 点，实际执行两种流程：连续 5 轮；先 2 轮再从 last.pt 续训至 5 轮。
- 两种流程的最终模型参数逐位相同；每轮训练/验证 loss、本轮/下轮学习率完全相同。实际 checkpoint 保留 scheduler horizon=100、Adam/.001/.1、raw prior 与 revision2。
- 训练指令中的 Bash 代码块已进行语法检查，训练命令通过项目参数解析；试跑命令无任何 `--max-*` 数据限制。

本次小样本仅验证调度与恢复正确，**没有证明修复模型塌缩，也没有执行服务器全量训练**。用户接下来跑 5 轮后应结合验证 AUC/AP 与新日志判断；不能把旧 none-scheduler checkpoint 当作新实验续训。

## 证据

- [真实训练验证 JSON](../../runs/warmup-cosine-20261208/verification.json)
- [验证脚本](../../runs/warmup-cosine-20261208/verify_cli.py)
- [命令与 Bash 检查](../../runs/warmup-cosine-20261208/guide_validation.json)
- [控制台日志](../../runs/warmup-cosine-20261208/verify_cli.log)

实现：`utils/schedulers.py`、`options.py`、`train_interface.py`。对照来源：`models/MSS-Net/main.py` 的 warmup/scheduler 构造逻辑。短周期 `schedule_epochs <= warmup_epochs` 当前明确拒绝；如需纯余弦可设置 `--warmup-epochs 0`。
