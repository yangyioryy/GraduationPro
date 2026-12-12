# 尺度控制候选：修改与服务器训练

更新日期：2026-12-12。先完整阅读本页再执行；本页记录的是待验证的模型改造，不是已证实超过 ResNet 的方案。

## 本次修改

| 选项 | 历史行为（默认） | 候选行为 |
|---|---|---|
| `--fusion-value-norm` | `none` | `layernorm`：三路投影、时间对齐和可选池化后，每个导联/时间点沿通道无参数 LayerNorm；规范后的同一特征用于 descriptor 和加权和 |
| `--morphology-residual-scale` | `1.0` | 固定系数，范围 `(0,1]`；例如 `0.1` 只缩放每个 MorphologyBlock 的残差分支，不缩放 skip、AGSI 或 DCI |

已有 `--fusion-gate-norm layernorm` 仅作用于池化后的 gate descriptor；新增 value normalization 会改变实际融合内容。残差系数不是可训练参数，也不是严格限制整条特征幅度的上界。新设置随 `model_config` 写入 checkpoint，推理和续训恢复保存值；旧 checkpoint 缺少字段时回到 `none/1.0`。默认计算和参数初始化顺序保持历史行为。

验证日志新增 `validation_fusion_values`，只在第一批验证样本采集实际 F1/F2/F3、投影规范前/后 RMS；它是整个第一批张量的 RMS，不能当作完整验证集均值。原 `validation_fusion_gate` 继续覆盖所有实际处理的验证记录，并增加按记录平均的 entropy（nats；规范化值除以 `log(3)`）。它的 `scope=full_validation` 指本次实际处理的验证范围；软件检查带 `max-*` 截断时不代表完整 fold 9，须同时看 `record_count` 和 checkpoint 的 smoke limits。验证不计算反向梯度，不额外运行一个模型 forward。RMS 或 gate 趋于一致不代表性能提高。

额外修正 PTB-XL 路径拼接：统一处理 CSV 内 `/` 和 `\` 分隔符，避免 Linux 将 Windows 反斜杠当文件名内容；这是平台兼容修正，不是模型性能改动。

上一轮报告中“只剩 F1”“F3 梯度更弱”的结论已更正：实际 F3 权重约 30%，所测样本上有作用；当前只确认尺度差异和 F2 直接融合权重偏低，根因尚待配对实验。详见 [诊断更正](mssnet-vs-resnet-root-cause-20261211.md)。

## 同步哪些文件

将本次更新包解压覆盖到**服务器项目根目录**，或同步以下文件，保持目录结构：

```text
models/mssnet_paper.py
models/factory.py
options.py
train_interface.py
inference.py
dataloader/dataloader.py
tests/test_scale_stability.py
docs/progress/scale-stability-server-training.md
docs/progress/scale-stability-design-20261212.md
docs/progress/mssnet-vs-resnet-root-cause-20261211.md
```

包里含 `manifest.json`，列出各文件 SHA256。数据集、ClinicalBERT 先验和历史 `runs` 仍使用服务器已有文件；本次候选从随机初始化开始，使用新的输出目录。

## 1. 环境与代码检查

以下命令在 Linux Bash 执行。在 tmux 内运行可避免 SSH 断开中断训练；`tmux attach -t scale1212` 可重新连接。

```bash
tmux new -s scale1212
```

进入 tmux 后：

```bash
conda activate mssnet
cd /home/csucp/data/yy/GraduationPro

export DATA_ROOT="$PWD/datasets/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
export PRIOR_PATH="$PWD/runs/priors/ptbxl_clinicalbert.pt"
export SCALE_OUTPUT_ROOT="$PWD/runs/scale-stability-1212"
mkdir -p "$SCALE_OUTPUT_ROOT"

test -f "$DATA_ROOT/ptbxl_database.csv"
test -d "$DATA_ROOT/records500"
test -f "$PRIOR_PATH"
python -c 'import torch; print("torch:", torch.__version__, "CUDA build:", torch.version.cuda, "available:", torch.cuda.is_available()); assert torch.cuda.is_available(), "Install CUDA-enabled PyTorch in this environment first"; print(torch.cuda.get_device_name(0))'
python train_interface.py --help
python -m pytest -q tests/test_scale_stability.py
```

如果服务器数据或先验位置不同，只修改前两条 export。CUDA 检查失败时先修复服务器环境；本地 CPU 验证不代表服务器 CUDA 已通过。

## 2. 先做一次短软件检查

完整 5000 点、缩小网络、每个 split 只取少量记录，确认新参数能训练、保存和恢复。输出目录必须是新的；本块只用于软件检查，不能比较模型性能。

```bash
test ! -e "$SCALE_OUTPUT_ROOT/smoke" || { echo 'smoke 已存在，请换一个新的目录名'; exit 1; }
python -u train_interface.py --preset paper --loss bce \
  --data-root "$DATA_ROOT" --prior-path "$PRIOR_PATH" \
  --base-dim 8 --fusion-dim 16 --attention-heads 2 \
  --paper-revision 2 --dci-input-norm layernorm \
  --fusion-value-norm layernorm --morphology-residual-scale 0.1 \
  --batch-size 2 --samples 5000 --device cuda --num-workers 0 \
  --optimizer adam --learning-rate 0.0003 --weight-decay 0 \
  --epochs 1 --schedule-epochs 100 --max-train-records 4 \
  --max-valid-records 4 --max-train-batches 2 --max-valid-batches 2 \
  --log-every-steps 1 --checkpoint-every-steps 1 \
  --output-dir "$SCALE_OUTPUT_ROOT/smoke"

python -u train_interface.py --checkpoint "$SCALE_OUTPUT_ROOT/smoke/last.pt" \
  --data-root "$DATA_ROOT" --output-dir "$SCALE_OUTPUT_ROOT/smoke" \
  --epochs 2 --device cuda --num-workers 0 \
  --max-train-records 4 --max-valid-records 4 \
  --max-train-batches 2 --max-valid-batches 2 \
  --log-every-steps 1 --checkpoint-every-steps 1
```

第二条命令恢复新字段和 Adam/scheduler/RNG 状态；无须再传 prior 或架构参数。软件检查不会加载测试集波形；正式实验命令中不要带这些 `max-*` 截断项。

## 3. 三组受控实验，先各跑 5 轮

| ARM | value norm | residual scale | 比较目的 |
|---|---|---:|---|
| `control` | none | 1.0 | 当前结构重新从头跑的对照 |
| `value-ln` | layernorm | 1.0 | 对照 A，只改变融合值规范 |
| `value-ln-scale01` | layernorm | 0.1 | 对照 B，只增加残差缩放 |

三组均为 full-width C64/D128、10 秒 5000 点、batch8、seed1234、BCE、Adam3e-4、wd0、dropout0、full DCI+入口 LN。5 轮只是初步可训练性检查；cosine 周期仍为 100，不能把第 5 轮尚未收敛的分数当最终效果。

下面代码每执行一次只跑一组。先用 `ARM=value-ln` 跑本次首选候选；把首行分别改成 `control`、`value-ln-scale01`，可运行配对对照。训练日志写在输出目录外，避免创建日志后把输出目录误判为非空。

```bash
ARM=value-ln
case "$ARM" in
  control) VALUE_NORM=none; RESIDUAL_SCALE=1.0 ;;
  value-ln) VALUE_NORM=layernorm; RESIDUAL_SCALE=1.0 ;;
  value-ln-scale01) VALUE_NORM=layernorm; RESIDUAL_SCALE=0.1 ;;
  *) echo '未知 ARM'; exit 1 ;;
esac
SCALE_OUT="$SCALE_OUTPUT_ROOT/$ARM"
test ! -e "$SCALE_OUT" || { echo "目录已存在：$SCALE_OUT，请续训或换新目录"; exit 1; }
set -o pipefail

python -u train_interface.py --preset paper --loss bce \
  --data-root "$DATA_ROOT" --prior-path "$PRIOR_PATH" --prior-mode raw \
  --base-dim 64 --fusion-dim 128 --attention-heads 8 --paper-revision 2 \
  --kv-stride 1 --fusion-stride 1 --fusion-gate-norm layernorm \
  --dci-input-norm layernorm --dci-mode full --backbone-dropout 0 \
  --fusion-value-norm "$VALUE_NORM" --morphology-residual-scale "$RESIDUAL_SCALE" \
  --samples 5000 --batch-size 8 --seed 1234 --device cuda --num-workers 4 \
  --optimizer adam --learning-rate 0.0003 --weight-decay 0 \
  --epochs 5 --scheduler warmup_cosine --schedule-epochs 100 \
  --warmup-epochs 3 --warmup-start-factor 0.01 --min-lr 0.000001 \
  --selection-metric macro_auc --early-stopping-patience 8 \
  --early-stopping-min-delta 0.001 --log-every-steps 20 --checkpoint-every-steps 100 \
  --output-dir "$SCALE_OUT" 2>&1 | tee "$SCALE_OUTPUT_ROOT/$ARM-pilot.log"
```

`--checkpoint` 未出现，所以是从头训练；它使用已有冻结先验，不重新下载 ClinicalBERT。三组参数初始化顺序保持一致，新开关不引入随机参数。不同硬件、CUDA kernel 和运行环境仍可能带来数值差异，应记录提交/更新包版本、PyTorch/CUDA、GPU 和日志。

## 4. 何时续训，如何续训

先保存并比较三组前 5 轮的完整 fold-9 指标。检查 loss/梯度是否有限、AUC/AP 是否有学习趋势、特征 RMS 是否持续失控。不要要求 gate 均匀或 F2 gate 必须变大；它们不是泛化指标。短期变化不足以判断优劣，可在同样预算下继续，保持三组比较范围一致。

如决定延长，将对应组恢复到最多 30 轮；这是**总 epoch=30**，不是额外训练 30 轮。实际已达到早停的 checkpoint 会恢复早停状态并停止；不要为跑满轮数清空早停。

```bash
ARM=value-ln
SCALE_OUT="$SCALE_OUTPUT_ROOT/$ARM"
test -f "$SCALE_OUT/last.pt"
set -o pipefail
python -u train_interface.py --checkpoint "$SCALE_OUT/last.pt" \
  --data-root "$DATA_ROOT" --output-dir "$SCALE_OUT" \
  --epochs 30 --device cuda --num-workers 4 \
  --log-every-steps 20 --checkpoint-every-steps 100 \
  2>&1 | tee "$SCALE_OUTPUT_ROOT/$ARM-resume.log"
```

Ctrl+C 会在当前 batch 保存后退出；同一条续训命令可继续。只恢复本组 `last.pt`；旧 paper-bce checkpoint 恢复的是旧架构，不会变成本次候选，显式传冲突新参数会报错。`best.pt` 仍按验证 AUC 保存，`last.pt` 用于恢复训练。

## 5. 需要发回的文件与最终评估

每组保留 `train_log.jsonl`、控制台日志、`best.pt`、`last.pt`；尤其关注 `validation_metrics`、`train_loss/valid_loss`、`validation_fusion_gate`、`validation_fusion_values`。新日志不含反向梯度统计；若后续需要检查梯度，应使用单独诊断，不把验证变成训练。

A/B 比较 value LN，B/C 比较 residual scale。以 fold 9 的 AUC/AP/F1@0.5、逐类指标及后期过拟合情况选择，微小差异需补其他种子。不要用 fold 10 挑参数、epoch、阈值。

只有方案和 checkpoint 选择规则固定后，再做完整 fold-10 推理：

```bash
ARM=value-ln
SCALE_OUT="$SCALE_OUTPUT_ROOT/$ARM"
python -u inference.py --checkpoint "$SCALE_OUT/best.pt" \
  --data-root "$DATA_ROOT" --device cuda --batch-size 8 --num-workers 4 \
  --progress-every-batches 40 --output-prefix "$SCALE_OUT/test_predictions"
```

这条命令会加载 checkpoint 保存的新配置，输出 CSV/JSON；默认阈值 0.5，无样本截断。三个 fullfold 测试结果若都已查看，应如实报告探索性质。

## 本地验证边界

本地已完成以下验证（CPU PyTorch 2.15.0，OMP/MKL=2）：

- 全套 **200 项测试通过**，含本次新增 36 项；覆盖原公式/训练 dropout/RNG 一致性、旧检查点缺字段迁移、新配置往返、冲突拒绝、诊断清理和跨平台路径。
- 原 `paper-bce/best.pt` 在完整 `[1,12,5000]` 输入上的输出与改前逐位一致，源文件 SHA256 保持不变。
- 真实 PTB-XL 5000 点、C8/D16、4 条 train/4 条 valid：新建 1 轮、续训到第 2 轮、2 条测试样本软件推理通过；新字段和日志已核对。
- 全宽 C64/D128、真实 fold-9 ECG 的候选前向/反向通过，loss 和参数梯度均有限。

本地旧权重回归和少量真实数据检查只能说明软件功能与兼容性；完整服务器 CUDA 收敛和相对 ResNet 的性能尚待上述实验验证。复核文件在 `runs/scale-stability-20261212/verification.json` 和 `documentation_checks.json`；本地检查不等同于在服务器执行本页命令。
