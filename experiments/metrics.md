# 训练曲线

通过 `experiments/run_all.sh` 启动的新训练会在每个 `base_train.log` 和 `chat_sft.log` 旁生成 `metrics.csv`。无需开启 W&B。默认配置全部完成后有 4 份预训练曲线和 7 份微调曲线。

在项目根目录查找正式实验曲线：

```bash
find results/full/main -name metrics.csv
```

| 列 | 含义 |
| --- | --- |
| step | 已完成的训练步数，从 1 开始。若有初始验证，第 0 行只记录初始状态 |
| loss_raw | 所有卡和梯度累积微批次按有效目标 token 数加权的交叉熵，不含正则项 |
| loss_smooth | 对 loss_raw 做衰减系数 0.9 的指数滑动平均，已校正初始偏差 |
| loss_rank_0 等 | 每张卡本步的有效 token 加权平均损失。卡号为进程 rank |
| loss_std | 各卡平均损失的总体标准差，按卡等权。没有有效目标的卡留空并排除 |
| val_bpb | 在该步更新后的模型上测得的验证 BPB，仅在验证步填写 |
| lr / lr_multiplier | 矩阵参数组的实际学习率和本步学习率倍率 |
| tokens / loss_tokens | 累计全局输入位置数和累计有效目标数。SFT 的后者排除提示词和填充 |
| time_s | 主卡累计训练步耗时，含前几步，不含单独的评估和存盘 |
| wall_time_s | 主卡从训练循环开始累计的实际秒数，包含此前评估和保存耗时，不含重启等待 |
| outer_round / outer_sync | DiLoCo 外层轮次和本步是否执行外层同步，DDP 留空 |

画训练曲线时过滤没有 loss_raw 的行。画验证曲线时只取 val_bpb 有值的行。原有控制台和 W&B 的训练 loss 使用主卡最后一个微批次的平滑值，与 CSV 口径不同。

DiLoCo 在外层同步时批量写出，DDP 每 10 步或验证时写出。结束时写完余下的行。中断重提时，恢复点以后的曲线会随训练一起重算。请保留原来的 CSV 和恢复目录。旧版本已经完成的阶段不会自动补生成历史曲线。
