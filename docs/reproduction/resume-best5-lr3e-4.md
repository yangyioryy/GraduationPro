# 从第5轮best以3e-4基础学习率分支续训

先同步 `scripts/fork_learning_rate.py`。如尚未同步数值稳定更新，还需同步 `options.py`、`train_interface.py`、`utils/attention.py`。以下在Linux服务器项目根目录、mssnet环境执行。

原续训入口会拒绝直接更改检查点的学习率，因此先创建独立分支，保留模型权重、Adam矩、随机数和第5轮进度，并一致重建调度器的学习率状态。原best.pt不变。

```bash
cd /home/csucp/data/yy/GraduationPro
conda activate mssnet

python scripts/fork_learning_rate.py \
  --checkpoint runs/paper-wd0-warmup-cosine/best.pt \
  --learning-rate 3e-4 \
  --output-dir runs/paper-best5-lr3e-4
```

此步只执行一次，目标目录必须新建或为空。生成start.pt、作为回退的best.pt、fork.json。

```bash
python -u train_interface.py \
  --checkpoint runs/paper-best5-lr3e-4/start.pt \
  --attention-backend math \
  --device cuda \
  --epochs 100 \
  --log-every-steps 20 \
  --checkpoint-every-steps 100 \
  --output-dir runs/paper-best5-lr3e-4 \
  2>&1 | tee train-best5-lr3e-4.log
```

这是从第6轮续至总共100轮，而非再训100轮。不重新warmup。基础学习率为0.0003，保持原100轮余弦的位置，第6轮实际约0.000299686，第100轮结束后下一步为0.000001。weight_decay仍为0，batch仍为8，其他模型与损失设置从检查点恢复。数学注意力是数值稳定执行选项，不保证长期泛化效果。

以后中断恢复，使用新目录的last.pt，不要再次运行分支脚本或反复使用start.pt：

```bash
python -u train_interface.py \
  --checkpoint runs/paper-best5-lr3e-4/last.pt \
  --attention-backend math \
  --device cuda \
  --epochs 100 \
  --log-every-steps 20 \
  --checkpoint-every-steps 100 \
  --output-dir runs/paper-best5-lr3e-4 \
  2>&1 | tee -a train-best5-lr3e-4.log
```

注意输出目录与`2>&1`之间必须有空格；否则重定向字符串可能被解析成路径的一部分。

本机已验证：原best模型、Adam状态和随机数与分支逐张量一致；学习率配置可以通过当前恢复校验；调度至100轮终点正确；已有目录不会被覆盖。证据在runs/lr-fork-verification/verification.json。未在服务器启动训练。
