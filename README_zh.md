# MSS-Net：基于 PTB-XL 的心电多标签分类

这是项目英文 README 的中文版，介绍如何准备数据、运行训练和测试，以及查看输出结果。项目使用 PTB-XL 的 500 Hz 心电记录训练 MSS-Net，对每条记录同时预测五类诊断超类。

> 本项目是模型训练与评估代码，不是经过临床验证的诊断工具。仅在 PTB-XL 测试集上的结果不能证明模型适用于其他数据集或真实临床场景。

## 论文机制实现（2026-12-07）

2026-12-10 增加可选DCI入口规范、分组AdamW和可恢复早停；默认保留原行为，详见[稳定训练与早停说明](docs/reproduction/稳定训练与早停验证说明.md)。本地配对实验尚未证明DCI候选带来泛化收益，不应把新增开关当作已验证的性能修复。

2026-12-09 门控修复：正式训练新增 `--fusion-gate-norm layernorm`，逐路规范送入融合门控的描述向量，保留原融合特征值。新建模型默认启用，旧检查点缺省恢复为 `none`。每轮验证日志包含三路门控统计。从头训练100轮、续训和推理见[新版训练指令](docs/reproduction/门控修复后100轮训练.md)。

最新训练入口已加入作者代码中的 3 轮线性 warmup + 余弦学习率调度。可以先跑 5 轮，同时固定 `--schedule-epochs 100`，再从检查点续训；学习率不会重启。请使用更新后的 [Linux 训练指令](docs/reproduction/全量训练复现指令.md)，验证边界见 [调度验证记录](docs/reproduction/warmup-cosine-validation-2026-12-08.md)。

2026-12-09 更新：已移除强制 math 注意力后端及 `--attention-backend` 参数，训练和验证交由 PyTorch 自动选择实现。遇到非有限 loss 或梯度仍立即中止，梯度异常时不会执行当前优化器更新，并保存独立故障证据。全量训练指令已更新为从头训练 100 轮、基础学习率 `3e-4`；旧检查点中的后端字段会被忽略。

2026-12-08 更新：新建 paper 模型默认 revision 2，补上 DCI 末端归一化，默认完整 K/V，并启用标签平滑（0.1 为假设系数）。旧检查点按 revision 1 兼容读取。CPU 对照中固定预测塌缩仍未修复；不要把通过软件检查当作有效训练。修改与证据见 [论文对齐验证报告](docs/reproduction/paper-alignment-validation-2026-12-08.md)。

文本先验另有可选 `--prior-mode centered` 实验：去除五个类别向量的共同成分，再统一到原平均范数，保留冻结的原始向量与 `H + Q`。默认仍为 `raw`；检查点保存处理模式。它不会自动更改 Adam、学习率或权重衰减。结果见 [先验预处理对照](docs/reproduction/prior-centering-experiment-2026-12-08.md)。

另有 [分类头对照实验](docs/reproduction/head-comparison-2026-12-08.md)：相同骨干初始权重下比较当前 PGFA、纯心电池化头和作者解码头适配版。诊断模块与正式模型分开；此次 8 条记录的 CPU 对照中三组均未解决固定预测，未自动替换正式分类头。

新增独立 `MSSNetPaper`，覆盖 GRN、FFT 通道调制 AGSI、DCI 自适应残差、三尺度 softmax 融合和冻结 ClinicalBERT 先验引导的 PGFA。默认仍为旧版 `legacy`；论文配置使用 `--preset paper`，需要先生成有来源记录的真实文本先验。

运行命令、形状流、公式 (1)–(5) 对应、检查点兼容性与复现假设见 [论文机制实现与运行指南](docs/reproduction/implementation-2026-12-07.md)。这是公开机制重建；已通过 48 项软件测试、真实 ClinicalBERT 先验生成及小规模 CPU 训练、恢复和推理；不代表已完成 100 epochs 或复现论文性能。下文原有默认命令继续描述 legacy 模型。
## 项目做什么

- 输入：12 导联心电信号。
- 输出：五个诊断类别各自的预测分数；同一条心电记录可以同时属于多个类别，因此这是一个**多标签分类**任务。
- 数据划分：遵循 PTB-XL 官方病人级划分，fold 1–8 用于训练，fold 9 用于验证，fold 10 用于最终测试。
- 训练目标：将 PTB-XL 的 SCP 诊断编码映射到五个诊断超类；对信号逐导联标准化，再截取或补齐到指定长度。训练集随机截取，验证集和测试集从信号中间截取。

五个输出标签及简称如下：

| 标签 | 含义 |
| --- | --- |
| `NORM` | 正常心电 |
| `MI` | 心肌梗死 |
| `STTC` | ST 段 / T 波改变 |
| `CD` | 传导异常 |
| `HYP` | 肥大相关改变 |

模型由时间卷积编码、多尺度特征融合、跨尺度注意力和 Query2Label 分类头组成。模型输出的是 logits；推理时经过 sigmoid 转成各类别概率，再按阈值转换为 0/1 预测。

## 目录结构

```text
MSS-Net/
├── dataloader/          # PTB-XL 元数据、标签和波形读取
├── models/              # MSS-Net 模型
├── utils/               # 多标签评估指标
├── tests/               # 自动化测试
├── datasets/            # 默认的 PTB-XL 数据目录
├── runs/                # 训练检查点、日志和测试输出
├── options.py           # 训练和推理共用的命令行参数
├── train_interface.py   # 训练入口
├── inference.py         # 测试集推理与结果导出
└── requirements.txt     # Python 依赖
```

## 环境与数据准备

在 Windows PowerShell 中进入项目目录，激活 `mssnet` Conda 环境并安装依赖：

```powershell
conda activate mssnet
python -m pip install -r requirements.txt
```

默认数据目录为：

```text
datasets/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
```

目录中需要包含 `ptbxl_database.csv`、`scp_statements.csv` 和 `records500/`。如果数据放在其他位置，可在训练和推理命令中通过 `--data-root` 指定数据集根目录。

## 先运行小规模检查

下面的命令使用真实心电记录，但只训练和验证少量数据，并只评估少量测试记录。它用于检查数据读取、前向与反向训练、检查点保存、推理和结果导出是否能够运行；**不能用来判断模型是否收敛或性能好坏**。

```powershell
python train_interface.py --device cpu --epochs 1 --batch-size 1 --samples 512 --base-dim 8 --max-train-records 2 --max-valid-records 2 --max-train-batches 1 --max-valid-batches 1 --output-dir runs/smoke
python inference.py --device cpu --checkpoint runs/smoke/best.pt --samples 512 --batch-size 1 --max-test-records 2 --max-test-batches 1 --output-prefix runs/smoke/test_predictions
```

正常完成后，`runs/smoke/` 中应有 `best.pt`、`last.pt`、`train_log.jsonl`、`test_predictions.csv` 和 `test_predictions.json`。

## 完整训练与测试

训练使用 fold 1–8，并在每轮结束时用 fold 9 验证。`best.pt` 保存验证集宏平均 Average Precision（`macro_average_precision`）最好的模型，`last.pt` 保存最新训练状态。

```powershell
python -u train_interface.py --device auto --epochs 30 --batch-size 8 --samples 5000 --log-every-steps 20 --checkpoint-every-steps 100 --output-dir runs/mssnet
```

训练结束后，用最佳检查点在 fold 10 上评估：

```powershell
python inference.py --device auto --checkpoint runs/mssnet/best.pt --samples 5000 --batch-size 8 --output-prefix runs/mssnet/test_predictions
```

`--device auto` 会在 CUDA 可用时使用 GPU，否则使用 CPU。完整训练和测试集评估可能耗时较长；CPU 上尤其如此。上面的小规模参数适合检查流程，不适合作为正式实验设置。

## 断点续训与进度

训练默认每 20 个训练 batch 打印并追加一次进度到 `train_log.jsonl`，每 100 个训练 batch 更新一次可恢复的 `last.pt`。可通过 `--log-every-steps` 和 `--checkpoint-every-steps` 修改间隔。

按 `Ctrl+C` 时，程序会在当前训练 batch 结束后保存状态。使用相同的数据、模型参数和输出目录，通过 `--checkpoint` 从 `last.pt` 恢复：

```powershell
python -u train_interface.py --device auto --epochs 30 --batch-size 8 --samples 5000 --log-every-steps 20 --checkpoint-every-steps 100 --checkpoint runs/mssnet/last.pt --output-dir runs/mssnet
```

检查点包含模型、优化器、学习率调度器、当前 epoch 和 batch 位置，以及数据加载器和随机数状态，支持从已保存的位置继续训练。断电或强制结束进程时，最近一次定期保存之后的训练进度可能会丢失。

## 输出结果怎么看

- `best.pt`：验证集表现最佳的模型，可用于测试集推理。
- `last.pt`：最近保存的训练状态，可用于断点续训。
- `train_log.jsonl`：逐 batch 进度和每轮训练、验证指标；每行是一条 JSON 记录。
- `test_predictions.csv`：每条记录的 `ecg_id`，以及每个类别的真实标签（`*_true`）、预测概率（`*_probability`）和阈值化预测（`*_prediction`）。
- `test_predictions.json`：测试划分信息、评估记录数、阈值和整体 / 分类别指标，包括宏平均 AP、宏平均 F1 和宏平均 ROC-AUC。

默认分类阈值为 `0.5`，可以用 `--threshold` 修改。如果某个评估子集中某一类别没有同时出现正、负样本，该类别的 AP 或 ROC-AUC 无法计算；JSON 中相应指标会记为 `null`。

## 常用参数

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--data-root` | 项目内的默认 PTB-XL 目录 | 指定数据集根目录 |
| `--output-dir` | `runs/mssnet` | 训练检查点和日志目录 |
| `--checkpoint` | 无 | 训练时恢复检查点；推理时必须指定模型检查点 |
| `--epochs` | `30` | 训练轮数 |
| `--batch-size` | `8` | 批次大小 |
| `--samples` | `5000` | 每条波形截取或补齐后的时间点数 |
| `--base-dim` | `64` | 模型编码宽度，必须是大于等于 2 的偶数 |
| `--device` | `auto` | `auto`、`cpu` 或 PyTorch 设备字符串 |
| `--threshold` | `0.5` | 将预测概率转换为 0/1 标签的阈值 |
| `--max-train-records`、`--max-valid-records`、`--max-test-records` | 不限 | 限制各数据划分读取的记录数，适合小规模流程检查 |
| `--max-train-batches`、`--max-valid-batches`、`--max-test-batches` | 不限 | 限制每个阶段处理的 batch 数，适合小规模流程检查 |

可通过以下命令查看完整参数列表：

```powershell
python train_interface.py --help
python inference.py --help
```
