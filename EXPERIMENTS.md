# nanochat 实验启动器使用说明

在训练服务器激活平时运行 nanochat 的 Python 环境，进入包含 `exp.py` 的目录。下面的命令都从这里运行。

## 已有 DDP 和 DiLoCo 底模，只补 IsoLoCo

1. **找底模。** 运行 `python exp.py list`，会列出实验名、当前读取的 checkpoint 路径，以及各底模的标签和最新步数。
2. **给已有底模做 SFT。** 把下方的 `DDP_TAG` 和 `DILOCO_TAG` 换成刚才列出的两个标签。

   ```bash
   python exp.py sft DDP_TAG DILOCO_TAG --dry-run
   python exp.py sft DDP_TAG DILOCO_TAG
   ```

   第一行只打印计划。第二行分别从两个底模的最新 checkpoint 开始，按相同的公共 SFT 配置依次微调。要比较同一训练步数，可追加 `--step 5000`，前提是两个标签下都保存了第 5000 步。

3. **补跑 IsoLoCo。** 先核对预训练预算，再启动。该实验完成预训练后会自动用生成的底模做同步 SFT。

   ```bash
   python exp.py isoloco --dry-run
   python exp.py isoloco
   ```

当前预设是 D12、上下文 2048、全局 batch 524288 tokens、预训练 21400 步。预训练和 SFT 的每卡 micro-batch 分别为 8、4。SFT 默认跑一轮，并从新的优化器状态开始。要和历史结果对照，先把公共配置改成历史实验实际使用的值。[默认配置](runs/experiments.json)

## 在同一套训练流程里比较 GPT 和 LLaMA

第一次上四卡服务器，建议先用下面两条命令检查流程。第一条仅打印命令，第二条会实际训练、聚合并写出 checkpoint。

```bash
python exp.py llama-isoloco --smoke --dry-run
python exp.py llama-isoloco --smoke
```

`--smoke` 保留模型尺寸、上下文和 batch。预训练共 3 步，DiLoCo 和 IsoLoCo 使用 H=2，第 2 步正常聚合，第 3 步补同步。随后从第 3 步底模做 2 步同步 SFT。短跑关闭评测、采样和线上 W&B，输出标签加 `-smoke`，正式配置不变。重复短跑可加 `--suffix v2`。只检查已有底模的微调可用 `python exp.py sft DDP_TAG --smoke`。短跑仍需准备好相应数据和 tokenizer，并预留正式模型的显存与 checkpoint 空间。首次编译和 SVD 会占用时间，短跑结果只用于检查流程。

四卡短跑结束后，在 `chatsft_checkpoints/llama-isoloco-d9-4gpu-smoke/meta_000002.json` 核对 `model_config.architecture` 为 `llama`、`user_config.model_step` 为 3、`supervised_tokens` 大于 0。这个计数汇总所有卡实际参与损失计算的目标 token，排除提示和填充中掩码为 0 的位置。关闭验证时 `val_bpb` 为 `null`。

以下命令使用 nanochat 的 tokenizer、数据、Muon/AdamW 内层优化器和 SFT 任务。每组先从随机初始化开始预训练，再从该组的最终权重做同步 SFT。

```bash
python exp.py llama-ddp llama-diloco llama-isoloco --dry-run
python exp.py llama-isoloco
python exp.py llama-ddp llama-diloco
```

第一行预览全部六个阶段。第二行单跑 IsoLoCo，第三行补两组对照。如果已经有本项目训练的 LLaMA 底模，运行 `python exp.py list` 查看标签，再执行 `python exp.py sft llama-isoloco-d9-4gpu --suffix v2`。SFT 根据 checkpoint 自动选择架构，旧版缺少架构字段的权重按 GPT 读取。

三个 LLaMA 预设采用 isoloco 178M 配置的主干尺寸，9 层、宽度 1024、8 个 Q/KV 头、SwiGLU 中间维度 2688，默认全长因果注意力。预训练每卡 micro-batch 为 4，步数和总 batch 继承公共配置。实际参数量取决于 nanochat 词表。这里使用原生 PyTorch 实现，权重文件采用 nanochat 格式。Hugging Face 和原版 isoloco 的 checkpoint 需要另行转换和匹配词表。

自定义实验时，在该实验的 `base` 中设置 `"architecture": "llama"`。可用 `depth`、`hidden-size`、`head-dim`、`kv-heads` 和 `intermediate-size` 调整模型。默认每头 128 维，KV 头数须整除查询头数。若要单独比较架构，可让 GPT 和 LLaMA 都用 `"window-pattern": "L"`，并记录实际参数量和训练 token 数。

### 如何对照原版 IsoLoCo

建议先在同一架构内比较三种预训练方法，固定 tokenizer、数据顺序、训练预算及 SFT 配置，再看结论能否迁移到另一种架构。GPT 和 LLaMA 各自训练和聚合，两个架构的参数无法直接逐层平均。旧 GPT 底模可直接做 GPT 的 SFT。

| 配置 | 本项目四卡 `llama-isoloco` | 原仓库 `hparams/178M/sweeps_main/r8_sweep_isoloco.yaml` |
|---|---|---|
| worker 数 | 每卡 1 个，共 4 个 | 每卡 2 个虚拟 worker，共 8 个 |
| 预训练 token 预算 | 21,400 × 524,288 = 11,219,763,200 | 配置值 3,552,440,320 |
| H | 100 | 30 |
| 外层学习率、动量 | 0.75、0.9 | 1.8、0.8 |

这里对齐了原版的主干尺寸。数据、词表、优化器和训练预算仍有差异，不能据此声称复现了原仓库实验或匹配了 FLOPs。当前四卡预设每个 worker 每步处理 131,072 个 token。记录预训练日志中的实际参数量和 FLOPs 估计，以及 SFT 元数据中的 `step`、`supervised_tokens` 和 `user_config`，方便核对预算。使用已有 DiLoCo 或 IsoLoCo 底模时，优先选择元数据里 `diloco_sync_before_checkpoint` 为 `true` 的步数。未同步的中间公共权重只代表 rank 0。

## 常用命令

| 想做的事 | 命令 |
|---|---|
| 从头依次跑三种方法，各自接 SFT | `python exp.py ddp diloco isoloco` |
| 只跑 IsoLoCo 预训练 | `python exp.py isoloco --base-only` |
| 扫 IsoLoCo 的 H = 50、100、200、500 | `python exp.py h-sweep` |
| 在指定四张卡上跑 | `python exp.py isoloco --devices 0,2,4,6` |
| 从指定 checkpoint 再做一版 SFT，单独保存 | `python exp.py sft DDP_TAG --step 5000 --suffix v2` |
| 用另一份实验配置预览队列 | `python exp.py isoloco --config runs/my_experiments.json --dry-run` |

默认启动四个进程。若服务器已设置 `CUDA_VISIBLE_DEVICES`，启动器使用其中列出的卡数；显式传 `--devices` 可以覆盖该设置。队列按顺序使用同一组 GPU，某个阶段失败时停止。如果预训练已经跑完、SFT 中断，可以用 `python exp.py sft 已生成的底模标签` 单独启动 SFT。

## 批量实验怎么写

默认配置中的顶层 `base` 和 `sft` 是共用参数。`experiments` 下每个名字都是可以传给 `exp.py` 的实验名，各实验可以覆盖自己的 `base` 和 `sft` 参数。`python exp.py sft TAG` 读取顶层 `sft`。配置键与训练脚本的长参数同名，去掉开头的 `--`。

**例一：同一批已有底模，比较两种 SFT 初始学习率。** 新建 `runs/sft_lr.json`，写入下面的完整配置。这里只需要 SFT 设置。

```json
{
  "sft": {
    "device-batch-size": 4,
    "load-optimizer": 0,
    "init-lr-frac": [0.4, 0.8]
  },
  "experiments": {}
}
```

```bash
python exp.py sft DDP_TAG DILOCO_TAG --config runs/sft_lr.json --dry-run
```

预览应显示 **4 个 SFT 阶段**：两个底模各跑两种学习率倍率。每组共用对应底模的权重，输出标签带 `init-lr-frac` 的取值。确认后去掉 `--dry-run`。如果想给每组固定 100 次参数更新，在 `sft` 中加 `"num-iterations": 100`。

**例二：扫预训练参数。** 默认配置里的 `h-sweep` 就是可运行的样例。写在 `base` 中的数组会为每个取值单独预训练；写在 `sft` 中的数组会对同一个底模分别微调。多个数组会取全部组合。若只想测试两对指定的外层学习率和动量，把每对写成一个命名实验。训练中途触发的 `eval-every` 和 `core-metric-every` 需要是 H 的整数倍。间隔大于或等于总步数时，结束前会补同步，无需对齐 H。

## checkpoint 在哪里

默认根目录是 `~/.cache/nanochat`，设置了 `NANOCHAT_BASE_DIR` 时会使用该目录。可直接用 `python exp.py list` 核实当前路径。

- 预训练权重在 `base_checkpoints/<底模标签>/`。
- SFT 权重在 `chatsft_checkpoints/<输出标签>/`。例如 `python exp.py sft my-ddp --step 5000 --suffix v2` 从 `my-ddp` 读取，写入 `chatsft_checkpoints/my-ddp-step5000-v2/`。
- 遇到 `Output already exists` 时，先看提示的是哪个阶段。要复用底模就用 `sft`；要另存一组实验就加 `--suffix`。后缀只参与命名，学习率、随机性和训练预算由实际训练配置决定。
