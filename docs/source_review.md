# 基线源码审查与简历事实核查

审查基线：`f659b55761b754d306bd140573493a6543cafd7f`。本阶段不修改 `model/`、`trainer/`、原始数据类或原始推理入口，不运行训练。

## 模型结构与推理

| 模块 | 代码位置（基线行号） | 实际行为 |
|---|---|---|
| Config | model/model_minimind.py:10–43 | 默认 H=768、8 层、8 Q / 4 KV heads、D=96、vocab=6400、FFN=2432；dense，RoPE buffer 32768 |
| RMSNorm | 同文件:50–60 | FP32 计算均方和归一化，再转回输入 dtype；无均值中心化 |
| RoPE | 同文件:62–84 | cos/sin 非持久 buffer；缓存长度决定位置偏移，可选 YaRN（本权重正常配置未启用） |
| GQA | 同文件:86–134 | Q=768×768，K/V=384×768，O=768×768；Q/K 另有 head_dim=96 的 RMSNorm |
| Cache | 同文件:119–123、214–236 | 每层 K/V 保存 `[B,S,4,96]`，先拼接历史，再保存原生 KV heads，之后才 repeat_kv |
| Attention | 同文件:124–133 | 无历史且序列>1时可走 SDPA causal；decode 走手写 attention；历史长度对应非方形因果 mask |
| SwiGLU FFN | 同文件:136–146 | `down(silu(gate(x))*up(x))`，三个无 bias 线性投影 |
| Residual | 同文件:183–199 | pre-norm；attention 输出加 residual；再 norm→FFN→残差 |
| Embedding/LM head | 同文件:201–212、239–260 | token embedding 与 LM head 共享权重；末尾 RMSNorm；loss 内部进行 next-token shift，ignore_index=-100 |
| Generation | 同文件:262–296 | prefill 完整输入；之后有 cache 时仅输入新增 token；无 cache 时每次重算完整序列。原生 use_cache 生效 |

原生 generation 支持 temperature、top-k、top-p、repetition penalty、采样/贪心、EOS。达到 max_new_tokens 或 batch 全部结束停止；返回包含输入的完整 token 序列。独立实验封装直接调用 forward，保留相同因果语义，最后一位置 LM head 避免无关输出投影；测试交叉验证原生 generate。性能实验强制固定步数、忽略 EOS，能力评测开启 EOS。

`expand` 本身通常为 stride=0 的 view，但随后的 `reshape` 能否共享底层存储取决于布局。当前 GQA（4→8 heads）结构实测 repeat_kv **分配新存储**。不能宣称“expand+reshape 直接降低推理显存”。GQA 的理论节省来自 K/V 投影维度及扩展前的原生 KV head 缓存；不等于整机统一内存或峰值设备内存节省。缓存仍使用 torch.cat，每步存在拷贝，未使用预分配 buffer。

## 数据与训练

- `dataset/lm_dataset.py:40–58`：PretrainDataset 读取 JSON `text`，截断至 max_length−2，添加 BOS/EOS，padding 位置 label=-100；语言模型内部 shift 预测下一 token。
- `dataset/lm_dataset.py:61–122`：SFTDataset 读取 conversations，应用仓库 tokenizer chat_template。`generate_labels:91–108` 将所有 label 初置 -100，匹配 `<|im_start|>assistant\n` 后到 `<|im_end|>\n`（含终止符）计算 loss；支持多轮 assistant，user/system/header 不计算 loss。若 assistant 内容截断且找不到 EOS，可能将截断尾部/padding 纳入 label；匹配依赖精确 token 边界，值得后续单独检查。数据预处理还随机添加/移除 system 和空 think 标签。
- `trainer/train_pretrain.py:26–72`、`train_full_sft.py:26–73`：autocast、loss/accumulation_steps、GradScaler、梯度裁剪、AdamW、定期权重保存。FP16 使用 GradScaler，BF16 不启用 scaler。尾部不足一个累积窗口仍除固定 accumulation_steps，有轻微缩放差异风险；此阶段不修改。
- `trainer/trainer_utils.py:42–43`：`lr*(0.1+0.45*(1+cos(pi*step/total)))`，从峰值向 10% 衰减，**没有 Warmup**。
- `trainer/trainer_utils.py:46–53`：环境 RANK 检测，NCCL DDP，每个 local rank 一块 GPU。训练脚本使用 DistributedSampler；实际 Notebook `torchrun --nproc_per_node=2`。
- `trainer/trainer_utils.py:65–118`：纯 FP16 state_dict 与 resume 检查点分开；后者含 model、optimizer、epoch、step、world_size、scaler 等。resume 采用临时文件再替换。
- `trainer/trainer_utils.py:121–133`：原始 init_model 采用 `strict=False`，本阶段实验改用独立严格加载器，避免掩盖不兼容，不修改原始接口。
- `eval_llm.py` 是交互式生成入口；`scripts/eval_toolcall.py` 是工具调用评估；无本阶段要求的固定轻量中文多任务对照体系。

## DPO 与 GRPO：实现存在，个人实验尚无证据

- `dataset/lm_dataset.py:125–196`：DPO chosen/rejected 各为对话列表，assistant token loss mask，移位后输入与标签。
- `trainer/train_dpo.py:25–50`：带 mask 的 response log-prob 求和；`-logsigmoid(beta*((logπc-logπr)-(logrefc-logrefr)))`；第176–179行冻结 reference，初始化自相同基础权重。
- `trainer/train_grpo.py:31–67`：长度区间奖励、重复惩罚、检测 `</think>` 的长度/次数奖励；另调用本地 learned reward model。并非纯规则奖励，也没有严格验证 `<think>` 与 `</think>` 成对闭合及顺序。
- `trainer/train_grpo.py:70–201`：rollout 多响应，组内标准化 reward 得 advantage，冻结 reference，KL 惩罚，GRPO clipped ratio 或默认 CISPO，completion mask，更新 policy；`trainer/rollout_engine.py` 提供 torch/SGLang rollout 后端。
- 本地资料只有 Pretrain/SFT，没有 DPO/GRPO 权重、运行日志或个人修改记录。因此不能声称已完成偏好训练、发现 Reward Hacking 或加入并验证格式惩罚优化。

## 原简历逐条审查

1. 架构条目：可写“基于 MiniMind 复现并分析 Decoder-only、RoPE、RMSNorm、GQA、KV Cache”，不宜称全部由个人原创搭建。删除 expand+reshape 直接降显存的因果说法。新增量化以本阶段真实 benchmark 与结构统计为准。
2. 训练条目：Notebook、日志和权重支持完成 Pretrain+SFT、FP16、双进程 DDP、梯度累积（Pretrain 8，SFT 1）。Warmup 不成立。Assistant Loss Mask 为上游已有，暂无“个人调整并解决 prompt 重复”的证据。
3. 对齐条目：目前只能写“阅读/分析 DPO、GRPO 实现”，不得写实际完成对齐或 reward hacking 优化。观察到的 SFT/Pretrain 差异不能归因为单独 Loss Mask 技术。

模型参数分布及 MHA/GQA/MQA 对照见 `results/gqa/parameters.json`。权重与配置对应、训练命令、进度证据见 `docs/weights_and_training.md`。本阶段只增实验代码、数据、测试及文档，保留原模型行为。
