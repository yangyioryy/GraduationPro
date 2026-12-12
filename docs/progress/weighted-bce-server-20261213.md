# 温和正例加权 BCE：服务器单次实验

本次只把原 value-LN 的普通 BCE 改为正例加权 BCE。权重为 `clip(((1-p)/p)^0.5, 1, 3)`，p 仅来自有支持标签的训练折 1–8，包含全部训练元数据，不受调试截断影响。fold9 选择模型，fold10 不参与权重或阈值选择。默认 power=0 完全保留普通 BCE。

脚本已对照旧 value-LN checkpoint 的配置：residual scale=1，full DCI，value/input/gate LayerNorm，raw prior，Adam 3e-4、wd0、batch8、seed1234、5000 点、64/128 宽度、8 heads、revision2、stride1。调度仍按 100 轮，实际最多 30 轮，验证 macro-AUC 连续 8 轮没有超过参考值 .001 时早停。它只训练，不自动测试 fold10。

在服务器项目目录执行；先更新代码并确认已有真实 prior，不要重新生成：

```bash
cd /home/csucp/data/yy/GraduationPro
conda activate mssnet
git pull --ff-only
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
# 若 CUDA=False，先按服务器驱动安装匹配的 CUDA Torch；requirements.txt 不保证 CUDA 版。
bash -n scripts/run_weighted_bce_20261213.sh
bash scripts/run_weighted_bce_20261213.sh --dry-run fresh value-ln-power05
tmux new -s weighted-bce
# 进入 tmux 后，重新激活环境并切回项目目录：
conda activate mssnet
cd /home/csucp/data/yy/GraduationPro
bash scripts/run_weighted_bce_20261213.sh fresh value-ln-power05
```

`Ctrl+B` 后按 `D` 脱离；`tmux attach -t weighted-bce` 返回。脚本默认 `python`，可用 `PYTHON=/path/to/python`；数据与 prior 可通过 `DATA_ROOT` / `PRIOR_PATH` 指定，默认 prior 是 `runs/priors/ptbxl_clinicalbert.pt`。`NUM_WORKERS` 默认4。CUDA 预检会实际执行一个 GPU 运算；CPU Torch 会立即失败。dry-run 不创建目录、不需要 GPU。

新目录必须不存在，连空目录也拒绝，避免覆盖旧实验。checkpoint 位于 `runs/weighted-bce-20261213/value-ln-power05/{last,best}.pt`。控制台日志单独存入 `runs/weighted-bce-console-20261213/`，每次文件名唯一；不要用外层重定向提前创建输出目录。训练日志在输出目录的 `train_log.jsonl`。观察 batch 进度、非有限值报错与早停；Ctrl+C 会按现有训练逻辑保存可恢复状态。

中断后只显式续训同目录的 last.pt；不要从 best.pt 续训：

```bash
bash scripts/run_weighted_bce_20261213.sh --dry-run resume value-ln-power05 runs/weighted-bce-20261213/value-ln-power05/last.pt
bash scripts/run_weighted_bce_20261213.sh resume value-ln-power05 runs/weighted-bce-20261213/value-ln-power05/last.pt
tail -n 3 runs/weighted-bce-20261213/value-ln-power05/train_log.jsonl
```

续训从 checkpoint 恢复原权重、来源、loss、模型与优化器/调度/早停设置，不再读取频率重算。显式冲突的 loss/power 会报错。30 是总轮数上限，不是再追加30轮；已早停的运行也不会自动重置早停状态。启动打印的 `Resolved loss_config` 和 checkpoint 的同名字段保留精确权重、频率、power、cap及来源。

加权后的 raw sigmoid 保持原样，不能称为已校准患病概率；固定 .5 是不同代价偏好下的决策规则。F1 上升可能仅来自决策边界变化，不代表 AUC/AP 提升。加权 valid_loss 与普通 BCE 尺度不同，跨实验应比较同口径 AUC/AP、逐类指标与固定阈值 F1，不能直接比较两者 valid_loss 数值。先冻结方案，再决定是否评估 fold10；不利用测试集选权重或阈值。

这是一次候选实验，不承诺精度或召回提高。旧实验约每轮11分钟只能作估时参考；30轮约5.5小时，GPU/负载/早停会改变耗时。本地 CPU 验证不等于服务器 CUDA 训练或性能验证。

本次本地完整测试套件 **245 passed**。真实5000点数据的小宽度模型已验证 fresh 第1轮、resume 第2轮、2条记录推理；频率权重在保存/恢复后完全一致（约 `[1.118, 1.703, 1.755, 1.836, 2.658]`）。全宽随机初始化模型用真实输入完成有限 loss/backward，103个梯度张量全部有限；两个历史普通BCE checkpoint 的原输出逐位相等且文件SHA未变。2条推理仅用于软件检查，不代表泛化指标。证据为 `runs/weighted-bce-20261213/verification/latest.json`；尚未验证服务器 CUDA 训练或性能收益。
