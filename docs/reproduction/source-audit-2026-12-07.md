# MSS-Net 论文与代码复现核查

日期：2026-12-07。当前交付为实现前核查与范围草案，尚未完成新模型。

## 结论与来源

现有资料足以实现论文公开的完整机制，但不足以保证逐参数复原作者模型和数值结果。两份现有实现都与论文存在差异。

- 论文：docs/2026陈钰岭MICCAI.pdf，PDF 第 4–6 页方法，第 5 页图 2，第 7 页实验设置。已联合核对文字和渲染图。
- 作者本地 checkout：models/MSS-Net/MSS_Net.py；HEAD baefe264df0a45637b25d7cbe8fd64b8e6516707；origin https://github.com/origami-one/MSS-Net.git。未查询远端最新内容。
- 旧模型：models/MSS_net.py；当前训练/推理入口实际导入的是此版本。
- 通过 architect 角色另做了独立只读核对。

## 模块对照

| 论文 | 作者 checkout | 当前旧模型 | 复现决定需要明确 |
|---|---|---|---|
| 形态编码：31 点分组卷积、LN、扩展、GELU、GRN、投影，公式 1 | 24–42 行 stem 先分导联卷积后混合导联；99–129 行块含 GRN；299–310 行三个 stage 各两个块 | 28–58 行无 GRN，用 LayerScale；208–217 行三个 stage | 论文未公开完整宽度/深度；三 stage 不能直接称为严格等价三层；F1/F2 来源和形状必须写明 |
| AGSI：FFT、统计/归一化、每通道调制、逆变换、与 F2 残差 | 45–82 行使用 Hann 窗、log 幅度、频带池化、sigmoid 门；306–310 行在第三 stage 两个块中各做一次 | 无 FFT | 论文无 Hann；正文为 F2 后一次独立注入；频谱统计和门形状需按依据说明 |
| DCI 公式 2：Frhy 作 Q、去噪 F2 作 K/V | 154–191 行有显著性掩码、stride-8 K/V、CPE 和 LN | 86–143 行是逐导联注意力，无显著性掩码 | K/V 长度、通道投影与位置编码属于需要记录的工程细节 |
| DCI 公式 3：alpha=sigmoid(MLP(concat(Frhy,H)))；F3=Frhy+alpha*H | 187–195 行直接加投影 Q 和 attention，再 FFN；无 alpha | 103、137–141 行为输入无关 LayerScale | 新增真正输入相关的 alpha；保留原始 Frhy 残差；说明 alpha 是通道级还是 token 级 |
| 融合公式 4：三个尺度 softmax，权重和为 1，加权求和 | 197–225 行为拼接通道 sigmoid 后卷积 | 149–168 行为 FPN 拼接卷积 | 对齐三个尺度后做尺度 softmax 和求和，明确归一化轴 |
| PGFA：冻结 ClinicalBERT 的类别级描述，Q 跨注意力后 LN(H+Q) 分类 | 234–248 行仅加载 tensor，失败退回随机 embedding；250–272 行为两层完整 TransformerDecoder；默认 CPSC 九类先验 | 174–191 行随机标签查询 | 提供先验生成、标签校验；不能静默回退；全文不是要求患者级临床报告输入 |
| 损失公式 5：训练集频率校准、标签平滑、正负聚焦项 | main.py 引用缺失 utils.loss，无法核验实际实现 | train_interface.py:290 为普通 BCE | 增加可配置损失；tau、gamma 正负、平滑量及校准推理规则都需公开记录 |

## 已实测的作者代码错误

ModernECGBlock 在第 99 行的第二参数为 kernel_size，第 300、303、309–310 行却把浮点 dpr[i] 当第二位置参数传入。
在 mssnet 用 importlib 加载源码并实例化 MSS_Net(nOUT=5, base_dim=8, text_embed_path=None)，第 300 行初始化失败：

    TypeError: ... type must be tuple of ints, but got float

应改为明确的 drop_path 关键字参数。此错误已实测，作者 checkout 尚未改动。

作者 main.py:14–17 还依赖未随该 checkout 提供的 options、utils、dataloader 和 utils.loss；父项目同名模块也不满足它的全部 API，不能仅复制 main.py 作为训练入口。

## 缺失资源与假设

1. 作者未提供 ClinicalBERT checkpoint/revision、tokenizer、类别诊断描述、池化规则、embedding 文件及生成元信息。
2. mssnet 当前 torch=2.15.0+cpu、CUDA 不可用、未安装 transformers；检查到的 Hugging Face hub 缓存目录无 ClinicalBERT。
3. 可以采用公开 ClinicalBERT 并编写类别描述，但必须记录其来源且明确不是作者原始配置。合成 embedding 只能用于离线软件测试。
4. 论文未完整给出 encoder 配置、频谱门参数、alpha 粒度、投影层细节和损失超参数；正式设计需区分论文规定、源码继承和工程假设。
5. 图 2 与正文公式也有细节差别，例如 DCI 中图示的归一化/掩码路径。应明确以哪一项为主要依据。

## 实验边界

论文写明：500 Hz、10 秒、患者级 8:1:1、Adam、lr=0.001、weight decay=0.1、batch=64、100 epochs；报告 macro AUC/F1。

本项目为 PTB-XL 五大类 NORM/MI/STTC/CD/HYP、官方 folds 1–8/9/10，当前默认 AdamW、lr=0.001、weight decay=1e-4、batch=8、30 epochs、StepLR，按验证 macro AP 选择 best。当前协议与论文完整实验不能混同。

建议本次交付是完整网络机制、可运行接口与有边界的验证；CPSC2018、Shaoxing、PTB-XL 其他标签层级及全部论文数值复测需单独安排。

## 下一阶段交付草案

- 独立论文网络，保留旧模型。
- GRN、独立 AGSI、输入相关 DCI alpha、尺度 softmax、真正 PGFA。
- 真实先验生成脚本及含标签/模型来源的缓存。
- 新模型/损失的训练和推理配置、严格检查点识别。
- 模块语义测试、前后向、检查点与有限真实 ECG 验证；真实文本先验另列验证结果。
- 中文配置依据、运行命令及未公开细节说明。

以上为待确认范围，不代表这些代码已实现。