# 论文机制实现与运行指南（2026-12-07）

> **2026-12-08 版本说明：** 本文保留 revision 1 的实现与验证历史。当前新建 `paper` 模型默认 revision 2：DCI 残差后增加图 2 所示归一化，K/V 默认 stride 1，`paper` 预设启用标签平滑（系数 0.1 为假设）。旧检查点缺少 revision 时仍按 revision 1 构建，不改变其输出。Adam、学习率、weight decay 和 PGFA 的 `H + Q` 保留。当前结果与完整边界见 [修订验证报告](paper-alignment-validation-2026-12-08.md)。以下旧参数表不能覆盖新版配置。

本次新增独立的 `MSSNetPaper`，实现形态编码、GRN、AGSI、DCI、自适应尺度融合和冻结医学文本先验引导的 PGFA，并接入训练、检查点和推理。默认仍运行旧模型 `legacy`；选择 `--preset paper` 才使用论文机制配置。

这里的“实现”指公开机制的可运行重建，不代表作者未公开的参数、文本资源或论文数值已经复现。论文依据是 [本地 PDF](../2026陈钰岭MICCAI.pdf)：PDF 第 4–6 页（印刷页 470–472）方法、第 5 页图 2、第 7 页实验配置。历史差异见 [实现前核查](source-audit-2026-12-07.md)，该核查描述的是修改前状态。

## 1. 一条心电记录怎样经过网络

`B` 是批大小，`L` 是采样点数，`C` 是基础通道数，`D` 是融合宽度，`K=5` 是类别数。通道是网络学到的特征，12 导联是输入的测量维度，两者不同。

| 阶段 | 张量形状 | 含义 |
| --- | --- | --- |
| 输入 | `[B,12,L]` | 12 导联心电；内部增加单通道维度 |
| Stem + 第一阶段 | `F1=[B,C,12,ceil(L/2)]` | 提取较浅的形态特征 |
| 第二阶段 | `[B,2C,12,ceil(L/4)]` | 中间编码，不单独进入最终融合 |
| 第三阶段 | `F2=[B,4C,12,ceil(L/8)]` | 较深形态特征；记末维为 `T` |
| AGSI | `Frhy=[B,4C,12,T]` | 用完整时间频谱的统计量调节通道 |
| DCI | `F3=[B,4C,12,T]` | 每个导联内部跨时间匹配形态与节律 |
| 三尺度融合 | `Vout=[B,D,12,T]` | 投影、时间对齐、加权求和；`fusion_stride>1` 时进一步缩短时间轴 |
| PGFA | ECG tokens `[B,12*T,D]`，查询 `[B,5,D]` | 加入导联身份嵌入后，注意力可跨导联汇总 |
| 分类 | logits `[B,5]` | 五个独立分数；校准后 sigmoid 得到多标签概率 |

默认 `C=64,D=128`。各阶段使用两个形态块，共三阶段。时间卷积核写为 `(1,31)`，因为实现的轴顺序是导联在前、时间在后。卷积和 DCI 不混合不同导联的时间序列；GRN 与频谱统计会汇总导联/时间响应，最终 PGFA 明确汇总跨导联 token。PGFA 在展平前给融合特征加上可训练的 `[1,D,12,1]` 导联身份嵌入，让网络区分解剖导联。输入必须保持已核对的 PTB-XL 顺序：`I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6`；自定义信号也须按此顺序排列。

## 2. 公式与真实类对应

主网络见 [models/mssnet_paper.py](../../models/mssnet_paper.py)，损失见 [utils/paper_loss.py](../../utils/paper_loss.py)。

| 论文位置 | 实现 | 具体行为 |
| --- | --- | --- |
| 式 (1)，PDF 第 5 页 | `MorphologyBlock`、`GRN` | 深度时间卷积 → LayerNorm → 四倍通道扩展 → GELU → GRN → 投影，并带块残差；GRN 用导联/时间上的 L2 响应，再按通道均值归一化 |
| 第 3.2 节，PDF 第 5 页 | `AdaptiveGatedSpectralInjection` | 仅在最终 `F2` 后执行一次 rFFT、统计、通道调制、irFFT 和残差，不加 Hann 窗 |
| 式 (2)，PDF 第 6 页 | `DualCrossScaleInteraction` | 通道均值/最大值生成显著性 mask；`Frhy` 作 Q，去噪 `F2` 作 K/V，每个导联独立交叉注意力 |
| 式 (3)，PDF 第 6 页 | 同上 | `alpha=sigmoid(MLP(concat(Frhy,H)))`，每个 token/通道都有输入相关门，输出 `Frhy+alpha*H` |
| 式 (4)，PDF 第 6 页 | `GatedScaleFusion` | 对齐 `F1/F2/F3` 后，每个样本得到三个 softmax 权重（和为 1），再加权求和 |
| 第 3.4 节，PDF 第 6 页 | `PriorGuidedFeatureAggregation` | 冻结文本向量经可训练投影作为 Q；ECG 加导联身份嵌入后作 K/V；共享分类器作用于 `LayerNorm(H+Q)`，没有类别查询自注意力 |
| 式 (5)，PDF 第 6 页 | `PaperClassificationLoss` | 训练频率校准、标签平滑、正负非对称聚焦，类别求和后批次平均 |

**AGSI 的能力边界：** `s` 是每个通道在导联和频率上的平均幅值，再按通道均值归一化；两层 MLP（GELU）输出 `[B,4C,1,1]` 的 `gamma`，末层没有 sigmoid 限幅。同一通道所有频点乘同一个标量。因此逆变换等价于由完整频谱统计决定的时间域通道缩放，不能称为“逐频点选择滤波”。这是按论文“每通道调制”的文字作出的具体实现。

**注意力近似：** `paper` 预设的 `--kv-stride 8` 对 DCI 的 K/V 在时间上平均池化，降低长序列成本；这是明确的工程近似。`--kv-stride 1` 使用完整时间分辨率，内存和计算量明显增加。Q 和导联轴不池化。默认 `--fusion-stride 1` 不再缩短融合 token。

## 3. 先生成真实 ClinicalBERT 先验

在项目根目录的 PowerShell 中执行：

```powershell
conda activate mssnet
python -m pip install -r requirements.txt
python -m pip install -r requirements-clinical.txt
python scripts/generate_clinical_prior.py --cache-dir runs/hf-cache --output runs/priors/ptbxl_clinicalbert.pt
```

`requirements-clinical.txt` 是生成先验的可选依赖；常规训练和检查点推理不需要加载 Transformers。首次生成需要下载模型，也可在已有完整缓存时加 `--local-files-only`。下载、缓存或模型加载失败会报错，**不会生成随机向量或假先验作为离线替代**。

固定模型为 [emilyalsentzer/Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT)，模型和 tokenizer 均固定到 revision [`d5892b39a4adaed74b92212a44081509db72f87b`](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT/tree/d5892b39a4adaed74b92212a44081509db72f87b)。生成时使用 eval、冻结参数和 inference mode，取末层有效非特殊 token 的平均，不做 L2 归一化，默认最大长度 256。ClinicalBERT 仅参与这一步，不参与 ECG 训练反向传播。

类别描述来自 [configs/ptbxl_class_descriptions.json](../../configs/ptbxl_class_descriptions.json)，是本项目根据 PTB-XL 类别资料编写的通用生理/诊断描述，**不是作者原始文本，也不是患者报告**。固定行顺序为 `NORM, MI, STTC, CD, HYP`。先验文件保存向量及模型 revision、tokenizer、池化方式、文本、文本哈希等元信息；训练校验顺序、形状、有限非零向量和来源。合成向量只供软件单元测试显式允许，正式 CLI 默认拒绝。

## 4. 先做小规模 CPU 检查

以下小宽度、5000 点的 CPU 流程已完成实际验证，使用真实先验和少量真实 ECG。先完成先验生成，再运行：

```powershell
python train_interface.py --preset paper --prior-path runs/priors/ptbxl_clinicalbert.pt --device cpu --epochs 1 --batch-size 1 --samples 5000 --base-dim 8 --fusion-dim 16 --attention-heads 2 --max-train-records 2 --max-valid-records 2 --max-train-batches 2 --max-valid-batches 2 --output-dir runs/paper-reproduction-20261207
python inference.py --checkpoint runs/paper-reproduction-20261207/best.pt --device cpu --batch-size 1 --max-test-records 2 --max-test-batches 2 --progress-every-batches 1 --output-prefix runs/paper-reproduction-20261207/test_predictions
```

推理从检查点恢复网络、采样长度、先验和校准配置，无须再传 `--preset paper` 或 `--prior-path`。小样本里某类别只有正例或只有负例时，AUC 可能未定义；这不表示网络取得了有效性能。完整数据路径不同可加 `--data-root`。

## 5. 论文预设与完整实验

只有用户主动执行下面的训练命令才会开始完整训练；本次交付不自动启动 100 epochs：

```powershell
python train_interface.py --preset paper --prior-path runs/priors/ptbxl_clinicalbert.pt --device auto --output-dir runs/paper-full
python inference.py --checkpoint runs/paper-full/best.pt --device auto --batch-size 1 --output-prefix runs/paper-full/test_predictions
```

预设使用 5000 点（500 Hz、10 秒）、C64/D128、8 heads、K/V stride 8、融合 stride 1、Adam、学习率 0.001、weight decay 0.1、batch 64、100 epochs、无 scheduler、按验证 macro AUC 选 best（不可计算时回退到验证损失）。显式命令参数覆盖预设，例如小规模检查中的 `--epochs 1`。CPU 上完整训练开销很大；`auto` 仅在 CUDA 可用时选择 GPU。

五标签任务沿用官方 folds 1–8/9/10。损失的 `pi` 从截断小样本**之前**的完整有效训练元数据计算，并以 `1e-8` 为下限。原始 logits 记为 `x`，校准为 `z=x-tau*log(pi)`；训练、验证、推理统一使用该校准，再取 sigmoid。默认 `tau=1,gamma_pos=0,gamma_neg=4,label_smoothing=0`；这些数值是本项目的明确假设，论文没有逐项公开。阈值默认 0.5；若要调整，只能用验证集确定，再固定到测试集。

## 6. 检查点、续训和旧版本

新检查点包含网络名字、完整结构参数、冻结先验向量及来源、损失频率和校准配置、优化器/scheduler 配置以及训练恢复状态。`pgfa.prior_embeddings` 是持久 buffer；移动检查点后推理无需外部先验文件或 ClinicalBERT 下载。

```powershell
python train_interface.py --checkpoint runs/paper-reproduction-20261207/last.pt --device cpu --epochs 2 --output-dir runs/paper-reproduction-20261207
```

续训按检查点配置重建，再恢复训练状态；与保存配置矛盾的显式参数会被拒绝。不要用续训命令随意替换结构。普通旧模型入口仍默认 `legacy` 和 BCE；可识别的旧检查点继续走原网络，严格载入权重。缺失架构标识但具有旧网络 `inconv.*` 和 `q2l_head.*` 特征的检查点可识别为 legacy；未知结构和标签顺序不匹配会报错，不能把旧权重直接当 paper 权重。

## 7. 与作者实现的界限

按公开公式和正文优先实现，未直接替换或修补作者 checkout。三阶段各两个块、宽度、F1/F2 提取位置来自可用代码及本项目设计；论文没有充分公开这些细节。频谱统计的具体形式、GELU、token/通道级 alpha、时间对齐、投影和 DCI 不加位置编码均为记录在案的工程选择。PGFA 的导联身份嵌入在概念上继承作者代码的 `ECGPositionalEmbedding`，属于保留解剖身份的工程选择，并非论文公式明确规定；它只编码导联身份，不编码时间位置。文本 checkpoint、均值池化、新类别描述和损失超参数也不应冒称作者原始配置。

这里避免作者 checkout 中的静默随机先验回退，按正文在 `F2` 后只做一次 AGSI，并按式 (3)/(4) 实现输入相关残差门与三尺度 softmax。预设的 stride 8 保留显式近似；即使改为 stride 1，也不意味着已获得作者全部未公开细节。当前任务只覆盖 PTB-XL 五大类，未完成其他标签层级、CPSC2018、Shaoxing 或论文性能复测。

## 8. 已完成的验证与边界

以下为 2026-12-07 集成验证记录，运行环境为 `mssnet` 的 CPU；不是完整训练结果。

| 验证层次 | 实际结果 |
| --- | --- |
| 全量软件测试 | `pytest`：48 passed，14.96 秒；覆盖网络、先验、损失、检查点和兼容性 |
| 独立审查 | 审查到 `61211f1`，聚焦测试 38 passed，7.92 秒；分数聚焦指数的梯度、CLI 缩写处理、导联身份三项发现均已修复并获批准 |
| 真实模型与文本先验 | 固定 revision 的权重已下载并校验；真实 ClinicalBERT 生成 `[5,768]` 先验，`synthetic=False` |
| 默认尺寸真实 ECG 前向 | C64/D128、8 heads、kv8，真实 fold-10 `[1,12,5000]` 输入得到有限 `[1,5]` 输出；参数量 2,326,227 |
| 真实 ECG 训练与恢复 | C8/D16、2 heads、5000 点，训练 2 条、验证 2 条、各 2 批次，CPU 第 1 epoch 完成；从 `last.pt` 不带外部先验恢复到第 2 epoch，损失有限 |
| 真实 ECG 推理 | 从 `best.pt` 不带外部先验处理 2 条 fold-10 记录，生成 CSV 和 JSON |
| 完整性能实验 | 未执行 100 epochs 或全数据测试；小样本指标不能作为论文性能证据 |

默认尺寸前向的中间形状已核对：`F1=[1,64,12,2500]`，`F2/Frhy/F3=[1,256,12,625]`，`Vout=[1,128,12,625]`；三尺度 softmax 权重和为 1。

下载的权重为 435,778,770 字节，SHA256 为 `a18c4c260fb5c0978b86658615106d5617050b5f14dac6ceb5e0d8beb2f9f719`，与 Hugging Face LFS 一致。实际先验生成使用已经下载的缓存：

```powershell
python scripts/generate_clinical_prior.py --cache-dir runs/hf-cache --local-files-only --output runs/priors/ptbxl_clinicalbert.pt
```

先验产物为 `runs/priors/ptbxl_clinicalbert.pt`；训练恢复产物为 `runs/paper-reproduction-20261207/best.pt` 与 `last.pt`；推理产物为同目录的 `test_predictions.csv` 和 `test_predictions.json`。下载缓存和这些运行产物不纳入 Git。上述证据分别证明真实文本编码、真实心电前向、有限训练和检查点可用，不能推出模型已收敛、获得临床有效性或复现论文 AUC/F1。
