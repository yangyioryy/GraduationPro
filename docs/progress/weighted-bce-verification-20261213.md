# 温和正例加权 BCE：本地软件验证（2026-12-13）

## 已执行

- 改前全套测试：200 passed（57.98秒）；改后245 passed（56.43秒），其中新增45项针对公式、梯度、参数、恢复、推理和启动脚本的检查。
- 独立复核批准最终生产提交 `137fb7e`，未发现问题；独立聚焦45项通过（7.62秒）、全套245项通过（55.57秒）。
- 本地使用 `D:/miniconda3/envs/mssnet/python.exe`，CPU Torch；OMP/MKL线程数2。没有服务器连接或GPU训练。
- 使用实际 PTB-XL、实际冻结 ClinicalBERT prior，5000采样点、C8/D16、heads2，4条train/4条valid：新建第1轮、恢复到第2轮成功。两个检查点中的loss配置完全相同，scheduler last_epoch=2。
- 加权BCE权重来自完整训练折metadata，实际约 `[1.11762, 1.70333, 1.75534, 1.83648, 2.65750]`，即使软件检查只读取4条训练波形，频率来源也不被截断。
- 用软件检查的last.pt完成2条fold10样本的检查点加载/推理/CSV与JSON导出。仅用于软件功能检查，没有使用这些样本选择超参数；样本太少，指标为空或无意义，不能代表性能。
- 同一架构的全宽C64/D128、随机初始化、实际fold9 `[1,12,5000]` 输入完成候选加权loss反向：loss=0.7789785862，103个梯度张量全部有限。这不是完整训练或性能评估。
- 旧paper-BCE与上一轮value-LN的原checkpoint SHA256未变，修改前后同一完整5000点输入的logits逐位一致。
- Git Bash `bash -n` 通过；实际fresh dry-run生成的完整命令通过当前Python参数解析器核对：30轮上限、100轮scheduler、patience8/min_delta.001、power.5、batch8、lr3e-4、valueLN/residualscale1，并确认所有max-record/max-batch参数均未设置。测试覆盖fresh/resume dry-run、已有目录拒绝、只接受本目录last.pt；也实际运行本机CPU-only Torch拒绝CUDA预检的路径并确认没有创建输出/日志。成功的CUDA启动分支尚未本地执行。
- Bash脚本设置LF属性，服务器指令使用确认的项目路径，说明在tmux内激活Conda；日志放在输出目录外，fresh拒绝已有目录，resume只接受本目录last.pt。

## 证据与复算

- `runs/weighted-bce-20261213/verification/latest.json`：命令、退出码、实际loss_config、旧输出回归与fullwidth backward。
- `runs/weighted-bce-20261213/verification/cpu-20261213-001417/`：真实CPU检查日志、checkpoint和软件推理输出。
- `runs/weighted-bce-20261213/verification/verify_real.py`：真实数据短流程复算脚本；每次使用独立时间戳目录。
- `tests/test_weighted_bce.py`：45项聚焦测试。
- [独立复核](weighted-bce-review-20261213.md)。

以上说明实现可用且默认兼容；类别权重能否提升验证AP/AUC或精确率/召回，需要服务器完整训练确认。加权后的valid loss与旧普通BCE不能直接比较数值。实验指南见 [服务器单次实验](weighted-bce-server-20261213.md)。
