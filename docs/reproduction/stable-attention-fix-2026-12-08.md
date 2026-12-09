# 异常梯度机制与数值修复

> 历史调查记录：2026-12-09 用户因显存和速度开销要求移除 math 后端功能，已删除该执行策略及 `--attention-backend` 参数。下文的实现、测试结果和命令描述的是当时版本，不能用于当前代码。当前训练指令见 [全量训练复现指令](全量训练复现指令.md)。非有限 loss/梯度中止及独立故障证据保存仍保留；旧检查点的后端字段会被忽略。

## 结论

在已捕获的本机 CPU 复现中，极端梯度不是同一注意力函数应有的真实局部梯度：同一组投影后 Q/K/V、同一上游梯度，默认融合注意力产生 NaN，数学后端和 float64 注意力参考均给出有限、小量级的 Q/K 梯度。这是已验证的数值实现差异；不能把它误判为必须改变损失函数或靠梯度裁剪解决。

已加入可选注意力执行策略 `--attention-backend auto|math`，新 paper 训练默认 math；旧 paper 检查点未记录策略时也默认 math。策略不加入严格架构字段，不改变参数形状、论文公式、权重键、先验或损失。另在 `optimizer.step()` 前检查梯度并保存独立故障证据，防止坏梯度污染后续参数。

服务器 CUDA 仍需验证。数学后端可能更慢并增加显存，CPU 故障消失不能称为所有设备/完整训练已稳定。避免 NaN 与达到论文指标是两个验证目标。

## 为什么梯度会异常

DCI 使用 `softmax(QKᵀ / sqrt(d)) V`。输入特征和投影不断增长，会把打分推入很大的数值范围。对当前捕获样本，投影 Q 最大绝对值约 49,988，K 约 8,114；注意力打分最大绝对值约 **7.53e8**。这个量级下 float32 有效精度很粗，融合算法中的归一化及反向中间计算对误差更敏感。

以原 float32 Q/K/V 为起点，仅将注意力计算提升为 float64 作为参考，固定相同上游梯度，结果如下：

| 注意力计算 | Q 梯度范数 | K 梯度范数 | 梯度是否全部有限 |
|---|---:|---:|---|
| float64 math 参考 | 2.98e-9 | 3.12e-9 | 是 |
| float32 math | 2.78e-9 | 2.91e-9 | 是 |
| float32 默认融合路径 | NaN | NaN | 否 |

参考是“对已经投影出的 float32 张量进行双精度注意力”，不是完整模型双精度重训。float32 math 与参考并非逐位相同，但局部梯度量级合理且有限。不能因此宣称完整模型所有方向的梯度都很小。

具体CPU异常栈是 `ScaledDotProductFlashAttentionForCpuBackward0`，定位于 DCI 注意力。测得 float64 logsumexp 转回 float32 的最大舍入误差约31.95，显示极端范围的精度风险；没有逐行审计底层内核，不能断言这一个舍入步骤就是内核的唯一错误原因。将 K 减去序列均值后，打分仍达到约6.30e8，融合反向仍出现NaN，因此不能简单靠去均值修复。

数值证据：`runs/nonfinite-replay/attention-numeric.json`、`backend-probe.json` 与 `backend-probe.log`。

## 实际故障路径

从新上传的从头训练检查点（第4轮、300个batch已完成）开始，默认CPU路径得到：第301批梯度范数约2062，第302批约1.68e18，第303批loss仍约1.10但已有74个参数梯度非有限。原代码只检查loss，随后会无条件更新参数；下一批loss非有限才报错。

使用 math，从同一第300批模型/Adam状态出发，回放第301—308批，全部loss、梯度和参数有限。此对照保留完整C64/D128、5000点，但在CPU以microbatch1累积为8条再更新，因此不是服务器GPUbatch8逐位回放，也没有证明长期收敛。

数据：`runs/nonfinite-replay/paper-full-replay.json` 与 `paper-full-replay-math.json`。这批样本中的loss并非单调下降，不以通过8批的有限性测试宣称训练有效。

## 修改内容

1. `utils/attention.py` 提供限定作用域的 PyTorch math SDPA 选择，退出时恢复后端设置。
2. `options.py` 为 paper 预设和直接 `--model paper` 设置默认 math；legacy 默认 auto；显式 auto 可用于诊断。
3. `train_interface.py` 保存/恢复后端执行元数据，允许显式覆盖旧后端，保持架构与优化器恢复规则。
4. 反向完成后检查梯度。在非有限 loss 或梯度时，阻止当前 Adam 更新并保存 `failure.pt`/`failure.json`，包含输入、标签、ECG ID、梯度、模型/优化器、进度和运行版本。原 `last.pt`/`best.pt` 不被覆盖。故障证据不是承诺任意随机模型逐位重放的恢复点。

测试：99项通过；新增测试覆盖后端作用域恢复、旧检查点策略、极端打分数学参考、有限loss/坏梯度禁止更新以及故障文件保护。真实故障样本在生产训练函数中验证：auto被拦截且已有Adam矩状态不变；math完成一步。真实小样本新建训练/续训保存math策略，均通过。

## 接下来怎么验证训练

先同步 `options.py`、`train_interface.py` 和新增 `utils/attention.py`。不要继续用未检查梯度的旧入口长跑。

可以从健康的第5轮best分支开始，保留所有已学习权重和Adam状态，仅改变注意力执行方式，在新目录先到第10轮：

```bash
python -u train_interface.py \
  --checkpoint runs/paper-wd0-warmup-cosine/best.pt \
  --attention-backend math \
  --device cuda \
  --epochs 10 \
  --log-every-steps 20 \
  --checkpoint-every-steps 100 \
  --output-dir runs/paper-math-from-best5 \
  2>&1 | tee train-math-from-best5.log
```

执行前确认源best实际为第5轮且目录未使用。新分支继承原最佳分数，只有超过原最佳AUC时才生成新best.pt；没有新best时原来的第5轮best仍是基准，不要误认为它丢失。新分支last正常保存。

如需要从头对照，完整命令已更新在 `全量训练复现指令.md`，输出目录为 `runs/paper-stable-math`。数学后端必须在实际GPUbatch8上验证内存；增加的显存开销不能靠自动退回已知异常后端掩盖。

### 有效性与结构改进的顺序

- 首先确认数学后端在服务器不再产生非有限梯度，再比较第6—10轮的验证AUC/AP、loss和预测差异。
- 若仍退化，下一项应是从相同健康起点做较低学习率或注意力输入归一化的独立对照。此时才讨论进一步改变训练动力学，不能把小样本无NaN当成已解决泛化。
- 原始DCI/PGFA输入规范化与作者代码确有差异，但添加memory/query或投影后Q/K归一化会改变模型函数；不把它和数学后端修复同时加入，以免无法判断效果来自哪里。
- 不恢复全参数Adam weight_decay=0.1。梯度裁剪只适合有限但过大的真实梯度；它修不好NaN，且本次异常局部梯度并非数学参考中的真实爆炸。

原始两组best/last文件保留。没有执行任何服务器操作，未完成GPU全量或论文指标复现。
