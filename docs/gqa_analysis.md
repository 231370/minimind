# GQA 参数与缓存结构分析

配置为真实权重匹配的 H768、8层、8 Q heads、D96、vocab6400、FFN2432。以下 MHA/MQA 为随机结构对照，未训练、不比较能力。

| 结构 | Q/K/V/O 参数（每层） | Attention 每层（含 Q/K RMSNorm） | 全8层Attention | 整体去重参数 |
|---|---|---:|---:|---:|
| MHA，KV8 | 589824 / 589824 / 589824 / 589824 | 2,359,488 | 18,875,904 | 68,630,784 |
| 当前GQA，KV4 | 589824 / 294912 / 294912 / 589824 | 1,769,664 | 14,157,312 | 63,912,192 |
| MQA，KV1 | 589824 / 73728 / 73728 / 589824 | 1,327,296 | 10,618,368 | 60,373,248 |

理论投影数：Q=H×Qheads×D，K/V=H×KVheads×D，O=Qheads×D×H；Q/K norm 额外2D。整个模型：V×H + L×(Attention+3×H×FFN+2H)+H；Embedding/LM head 共享，计一次。所有理论值均与实际实例化后的 `parameters()` 去重统计相等。

当前 GQA 相对 MHA：Attention 参数减少 **24.99797%**（只算四投影时恰为25%）；整个模型减少 **4,718,592，6.87533%**。这是结构统计，不是训练质量或速度结论。

当前模型模块分布：共享 Embedding/LM head 4,915,200；8层Attention 14,157,312；8层FFN 44,826,624；每层两个 block RMSNorm 总计12,288；最终 RMSNorm768。合计63,912,192。

## 原生缓存

每层在 repeat_kv 之前保存 K/V `[B,S,KVheads,D]`。GQA每个KV head服务2个Q heads；MHA一一对应；MQA所有Q heads共享1组K/V。

```
logical KV bytes = 2 × B × S × KVheads × D × L × element_bytes
```

| B=1，S=512 | FP32 | FP16 | 相对MHA |
|---|---:|---:|---:|
| MHA | 24 MiB | 12 MiB | 100% |
| GQA | 12 MiB | 6 MiB | 50% |
| MQA | 3 MiB | 1.5 MiB | 12.5% |

随B、S、dtype字节数线性增长。64–2048长度、B1/4、FP32/FP16全表见 `results/gqa/cache_theory.json`，曲线见 `results/gqa/cache.png`。

`results/gqa/parameters.json` 中随机结构的实际cache在S64时分别为3 MiB、1.5 MiB、0.375 MiB（FP32），逻辑大小与底层storage大小均与公式一致。`results/gqa/real_sft_cache.json` 进一步使用**真实SFT权重**验证 S64 和S512，GQA分别1.5和12 MiB，16个K/V Tensor，每个shape `[1,S,4,96]`，理论/逻辑/storage字节一致。

## expand / reshape 不等于零拷贝

当前GQA的 repeat_kv 在 `expand(...).reshape(...)` 后 storage 指针改变，说明该具体布局分配额外存储。MQA在这次结构检查中仍可共享，MHA n_rep=1直接返回。view是否共享不能只凭函数名字判断。

50%描述的是持久KV缓存的逻辑字节减少，不是整体推理峰值设备内存节省。模型参数、RoPE buffers、激活、中间扩展K/V、attention scores、allocator/driver保留内存都另占空间。没有把MPS普通分配快照称为峰值，也未测整机统一内存作为KV缓存。更换MHA/MQA没有重新训练，不能据此评价质量损失。
