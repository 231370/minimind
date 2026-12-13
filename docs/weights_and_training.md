# 权重来源、完整性与训练日志

原始资料位于 `minimind_assets/`，未删除、覆盖、改名或重新训练。此次找到的是可直接加载的 PyTorch 归档文件，不是展开目录，因此无需重新打包。原始文件路径、字节数、SHA-256 全表见 `results/asset_manifest.json`。

统一入口 `weights/pretrain_768.pth` 与 `weights/full_sft_t4_seq512_768.pth` 是指向原文件的本地软链接，Git 忽略此目录。推理只读取纯权重；对 resume 检查点只用 `weights_only=True` 在 CPU 上检查，没有恢复 optimizer 或执行训练。

| 项目 | Pretrain | SFT |
|---|---|---|
| 原始路径 | minimind_assets/weights/pretrain_768.pth | minimind_assets/weights/full_sft_t4_seq512_768.pth |
| 大小（bytes） | 137684407 | 137685441 |
| SHA-256 | a900d8585a1ad9fc2c75454759368e10491978fe723d5dea1590e882be489029 | 3d9cc6ffc8f871e3821d69fcf3d8f0d922be84b5bfcbfef62903a20da14e3a3f |
| 保存 dtype | FP16 | FP16 |
| 本阶段推理 dtype | FP32 | FP32 |
| 参数量（共享权重去重） | 63,912,192 | 63,912,192 |
| 权重键数 | 91 | 91 |
| CPU / MPS 严格加载 | 均通过 | 均通过 |

共同结构：H768、8层、8 Q heads、4 KV heads、D96、vocab6400、FFN2432、dense。所有张量 finite，严格 state_dict 加载成功。权重不能独立反推出 Q heads、RoPE theta、训练上下文等所有无参数配置；这些采用相同基线源码默认值，并由 Notebook commit、无模型修改记录相互支持。形状清单、输出样本见 `results/weight_verification.json`。随机模型 smoke 独立标记，不用于正式性能或能力结论。

Tokenizer 来自同一基线仓库的 `model/tokenizer.json` 和 `tokenizer_config.json`，不联网加载远端 tokenizer；评测 manifest 固定二者哈希。Kaggle 没有单独归档 tokenizer 哈希，故无法额外证明历史运行时文件逐字节一致，但 Notebook 显示相同基线、无 tokenizer 修改。

## 训练配置的证据范围

| 参数 | Pretrain | 最终 seq512 SFT | 证据 |
|---|---:|---:|---|
| 基线 commit | f659b55761b754d306bd140573493a6543cafd7f | 同左 | 两 Notebook 已保存 git log/rev-parse 输出 |
| 训练设备 | 双 Tesla T4 | 双 Tesla T4 | nvidia-smi + torchrun 两进程 |
| FP16 AMP | 是 | 是 | `--dtype float16` |
| 每GPU batch | 32 | 16 | Pretrain 源码默认 / SFT 显式命令 |
| 累积步数 | 8 | 1 | 同上 |
| 有效全局 batch（满窗口） | 512 | 32 | batch × world_size × accumulation |
| 初始 LR | 5e-4 | 1e-5 | 默认/显式参数及日志 |
| 序列上限 | 340 | 512 | 默认/显式参数 |
| Epoch | 2 | 1 | 命令/日志 |
| 数据 | pretrain_t2t_mini.jsonl | sft_t2t_mini.jsonl | Notebook 加载路径与命令 |
| 数据版本/哈希 | 未知 | 未知 | 未保存语料 hash；未下载大数据 |
| 可确认末步 | 2/2轮，19848/19848 | 1/1轮，28304/28304 | 日志末尾；SFT resume epoch=0 step=28304 |
| 微批步数 | 39,696 | 28,304 | 各轮 iters 相加，不能称为 optimizer steps |
| 推算 optimizer step | 4,962 | 28,304 | 基于源码每8步/每1步更新；不等于独立计数器实测 |
| Warmup | 无 | 无 | 余弦衰减公式 |

Pretrain Notebook 先显示预装 Transformers 5.16.1 / datasets4.8.5，随后安装并实际导入显示 4.57.6 / 3.6.0；训练前导入检查优先于早期环境打印。NumPy2.1.3。Notebook 显示 Pretrain Torch2.11.0+cu128，SFT Torch2.11.0+cu130。Mac 环境只要求权重兼容，未复制 CUDA 环境。

SFT Notebook 包含早期两轮默认命令和最终自定义 `full_sft_t4_seq512` 一轮命令。本阶段使用后者：权重名、日志 `[1/1]`、28304末步和 resume 一致。不要把早期命令写成实际最终权重的训练配置。

SFT 初始化：Notebook 从自身 Kaggle Pretrain 输出复制 `pretrain_768.pth`，最终命令 `--from_weight pretrain`。这是来源链的文档证据；没有初始化时 SHA-256，不能作逐字节、不可抵赖的谱系证明。末期两个模型参数有差异本身不能证明初始化来源。

## 日志分析

`results/training/pretrain.csv` 有3970条记录，首个记录 loss8.4143、末记录1.7151；`sft.csv` 有2831条，首2.3439、末1.3174。各自首末LR为 5e-4→5e-5、1e-5→1e-6。生成了原始 loss、50个日志点移动均值、LR曲线。损失存在批间波动，未发现 NaN/Inf、Traceback 或 OOM 日志；这不证明没有未保存的中间异常。

两个日志均包含配置预期的最后一个 batch，支持已到达末步；不额外声称保存后清理过程或任意评测指标必然成功。日志中 `epoch_time` 是**预估剩余分钟数**，不是训练耗时。Notebook 的执行元数据提供了额外墙钟证据：Pretrain 第10单元 18,869.191秒（5小时14分29秒），最终 SFT 第7单元 11,550.603秒（3小时12分31秒），均 completed 且 exception=False。这是含进程启动、初始化、训练、日志IO与退出的单元耗时，不是独立GPU计算耗时；后者仍未知。记录见 `results/training/notebook_timing.json`，不从 ETA 推造耗时。

Pretrain 与 SFT 数据、目标 mask 和长度不同，loss 不可直接横比为能力提升。模型能力以固定样本真实输出和规则评分为准。
