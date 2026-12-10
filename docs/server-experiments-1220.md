# EXP1220 服务器实验指南

先完成 ResNet1D18+BCE 基线，再训练 backbone dropout=0.2，最后按资源运行 DCI bypass。三个实验均随机初始化。bypass 的 backbone dropout=0，与现有参考 `runs/paper-dci-ln-40ep` 比较，只改变 DCI 路径，不从 best15 热启动。

## 已有服务器：推荐工作流

服务器已有仓库、Conda、数据与先验时，从这里开始。下面项目路径按当前服务器记录填写，可按实际位置调整。先将本次本地提交推送或同步到服务器；仅执行 git pull 不能获取尚未发布的本地提交。本文档由 Git 跟踪，datasets、runs 和真实先验不由 Git 同步。

```bash
tmux new -s exp1220
# 以下命令均在新打开的 tmux shell 中执行
cd /home/csucp/data/yy/GraduationPro
conda activate mssnet
git pull --ff-only
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
export PYTHON=python DEVICE=cuda NUM_WORKERS=4
export DATA_ROOT="$PWD/datasets/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
export PRIOR_PATH="$PWD/runs/priors/ptbxl_clinicalbert.pt"
export OUTPUT_ROOT="$PWD/runs/exp1220"
test -f "$DATA_ROOT/ptbxl_database.csv"
test -f "$PRIOR_PATH"
```

默认数据、先验和输出均位于项目目录；无需重新创建环境。先做完整宽度64、batch8、5000点的 GPU 一批 smoke，检查实际显存容量。本地宽度8的 CPU 验证不能替代这一项。使用全新的 smoke 目录，避免覆盖旧结果。

```bash
python train_interface.py --preset paper --prior-path "$PRIOR_PATH" --data-root "$DATA_ROOT" \
  --base-dim 64 --fusion-dim 128 --attention-heads 8 --samples 5000 --batch-size 8 \
  --prior-mode raw --fusion-gate-norm layernorm --dci-input-norm layernorm \
  --backbone-dropout .2 --dci-mode full --device cuda --epochs 1 \
  --seed 1234 --optimizer adam --learning-rate .0003 --weight-decay 0 \
  --scheduler warmup_cosine --schedule-epochs 100 --warmup-epochs 3 \
  --warmup-start-factor .01 --min-lr .000001 --selection-metric macro_auc \
  --early-stopping-patience 8 --early-stopping-min-delta .001 \
  --output-dir runs/smoke-1220-gpu-fullwidth --max-train-records 16 \
  --max-valid-records 8 --max-train-batches 1 --max-valid-batches 1
```

smoke 成功后，在同一个 tmux shell 中用一条命令顺序启动两个优先训练；首项失败不会启动第二项。控制台输出重定向到独立日志，另一个终端用 tail 查看；`noclobber` 防止覆盖已有日志。

```bash
set -euo pipefail
set -o noclobber
bash scripts/run_experiments_1220.sh --dry-run dropout paper-dropout-02
bash scripts/run_experiments_1220.sh baseline resnet18-bce >runs/exp1220-baseline-console.log 2>&1 && bash scripts/run_experiments_1220.sh dropout paper-dropout-02 >runs/exp1220-dropout-console.log 2>&1
```

另一个终端用 `tail -f runs/exp1220-dropout-console.log` 查看控制台。完成两项后才运行可选 `bash scripts/run_experiments_1220.sh no-dci paper-no-dci`。后文提供中断恢复和产物检查命令。

## 可选：新服务器环境和数据

以下服务器地址为占位示例，请替换路径；不要在脚本中保存凭据。

```bash
rsync -av --exclude .git --exclude datasets --exclude runs ./ USER@HOST:/work/GraduationPro/
ssh USER@HOST 'mkdir -p /work/GraduationPro/runs/priors /data/ptbxl'
rsync -av /local/ptbxl/ USER@HOST:/data/ptbxl/
rsync -av runs/priors/ptbxl_clinicalbert.pt USER@HOST:/work/GraduationPro/runs/priors/
cd /work/GraduationPro
conda create -n mssnet python=3.11
conda activate mssnet
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
export DATA_ROOT=/data/ptbxl
export PRIOR_PATH=/work/GraduationPro/runs/priors/ptbxl_clinicalbert.pt
export OUTPUT_ROOT=/work/GraduationPro/runs/exp1220
export PYTHON=python DEVICE=cuda NUM_WORKERS=4
test -f "$DATA_ROOT/ptbxl_database.csv"
test -f "$PRIOR_PATH"
```

依赖安装成功不代表 Torch 支持 CUDA；检查失败应按驱动安装兼容 CUDA 构建。默认强制 `cuda`，本地 CPU 验证可设置 `DEVICE=cpu`。真实先验须有正确标签和元数据；恢复只用 checkpoint 内嵌先验。

## 小规模验证

保留 5000 点，限制记录和批次，使用独立目录。以下 smoke 只验证软件执行，不代表模型效果。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python train_interface.py \
  --model resnet1d18 --loss bce --base-dim 8 --device cpu \
  --data-root "$DATA_ROOT" --output-dir runs/smoke-1220-baseline \
  --samples 5000 --batch-size 2 --epochs 1 --scheduler none \
  --max-train-records 4 --max-valid-records 4 --max-train-batches 1 --max-valid-batches 1
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python train_interface.py \
  --checkpoint runs/smoke-1220-baseline/last.pt --epochs 2 --device cpu \
  --data-root "$DATA_ROOT" --output-dir runs/smoke-1220-baseline \
  --max-train-records 4 --max-valid-records 4 --max-train-batches 1 --max-valid-batches 1
python inference.py --checkpoint runs/smoke-1220-baseline/best.pt \
  --data-root "$DATA_ROOT" --device cpu --max-test-records 4 --max-test-batches 1 \
  --output-prefix runs/smoke-1220-baseline/test
```

paper smoke 将首条模型参数换成 `--model paper --loss paper --base-dim 8 --fusion-dim 16 --attention-heads 2 --prior-path "$PRIOR_PATH" --prior-mode raw --fusion-gate-norm layernorm --dci-input-norm layernorm --backbone-dropout .2 --dci-mode full`，并使用不同输出目录；bypass 使用 `--backbone-dropout 0 --dci-mode bypass`。

## 恢复与结果检查

Ctrl+B 后按 D 分离会话；`tmux attach -t exp1220` 恢复。建议逐项训练避免争抢显存。5000 点完整注意力可能占用较多显存；若修改 batch 等条件，应记录变更并避免把它当作相同控制条件。

启动器拒绝非空目录、普通文件、路径穿越及额外参数。dry-run 只打印命令。中断后必须用同一输出目录自己的 last.pt：

```bash
bash scripts/run_experiments_1220.sh --dry-run resume paper-dropout-02 "$OUTPUT_ROOT/paper-dropout-02/last.pt"
bash scripts/run_experiments_1220.sh resume paper-dropout-02 "$OUTPUT_ROOT/paper-dropout-02/last.pt"
tail -f "$OUTPUT_ROOT/paper-dropout-02/train_log.jsonl"
ls -lh "$OUTPUT_ROOT/paper-dropout-02/"
python inference.py --checkpoint "$OUTPUT_ROOT/paper-dropout-02/best.pt" \
  --data-root "$DATA_ROOT" --device cuda --output-prefix "$OUTPUT_ROOT/paper-dropout-02/test"
```

恢复保留架构、损失、优化器、调度、随机状态和早停状态，不注入 fresh 参数；已到最大轮数或已早停不会自动延长。恢复使用 checkpoint 保存的学习率和调度状态，不重新使用初始学习率。若重新连接后打开了新的 shell，请重新执行开头的 cd、conda activate 和全部 export 命令。

## 配置和解释边界

固定 folds 1–8/9/10、5000 点、seed1234、batch8、Adam3e-4、wd0、最多30轮、warmup/cosine 周期100轮、warmup3轮、早停 patience8/delta.001，按验证 macro AUC 保存 best。100轮是调度周期。paper 均用 raw prior、fusion LayerNorm、DCI input LayerNorm；只有 dropout 实验启用 backbone dropout=.2，注意力 dropout 保持0。历史全局 dropout 独立保留。

检查 best.pt、last.pt、train_log.jsonl 和配置，记录代码提交、硬件、耗时和 smoke 限制。推理产生 CSV 概率与预测及 JSON 指标。仅用 fold9 选择模型；fold10 是最终评估，不据此选超参数或阈值。现有推理固定 fold10，没有验证集阈值校准功能。单次训练和少量 smoke 结果均不能证明稳定收益。
