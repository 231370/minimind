# 第一阶段总报告（任务01—07）

执行日期：2026-12-13（Asia/Shanghai）。全部可执行任务已完成，未进行任何训练、付费API调用、master修改、上游同步或任务08实现。

## 1. 完成情况

|任务|状态|验收证据|
|---|---|---|
|01 环境|完成|独立venv，CPU/MPS smoke，开发分支；environment.md|
|02 审查|完成|基线源码行号与简历归属核查；source_review.md|
|03 权重|完成|两权重严格加载、finite/形状/共享权重验证，CPU/MPS推理，原始文件哈希，训练曲线|
|04 KV Cache|完成|6组×2模式×5次=60次正式测量；logits与greedy一致；raw/summary/plots|
|05 GQA|完成|MHA/GQA/MQA理论与实例化数目相等，真实SFT cache字节验证|
|06 评测体系|完成|200条固定集（60dev/140test），规则、哈希、断点续评、20项测试|
|07 对照评测|完成|A每模型140条、B每模型18条；无推理错误/遗漏，全量原始输出保留|

## 2. 环境与版本

本地 `/Users/toph/Documents/Projects/minimind`；origin为用户Fork `https://github.com/231370/minimind.git`，公开仓库。基线与保留master均为 `f659b55761b754d306bd140573493a6543cafd7f`，开发分支 `resume-optimization`。性能测量代码提交49863dc，正式能力评测提交21d4f0d。交付最新提交与push状态见最终对话及git log；各实验manifest记录实际测量时的commit，而不是事后替换为报告提交。

Apple M5、10CPU核、16GB统一内存、macOS26.6，Python3.9.6，Torch2.8.0、Transformers4.57.6。性能测试MPS，能力评测CPU（开发集试运行确认更快）。模型63,912,192参数，两份原权重FP16转FP32推理。

最早的环境/权重与结构probe发生在首次开发提交之前，manifest记录基线commit和当时tracked diff；新增脚本当时未追踪，随后在49863dc/21d4f0d固化。原核心源码始终等于基线，不能把probe metadata误称为当时工作树完全clean。正式benchmark在49863dc，能力评测在21d4f0d；数据及规则在正式测试前已提交。

## 3. 核心量化成果

性能表选256输入/256生成这一预先配置组；全6组都报告在kv_cache_report.md，没有只保留最大值。

|实验/依据|指标|Baseline|对照|变化|
|---|---|---:|---:|---:|
|KV实际MPS测量|吞吐（总token/平均时长）|无cache24.12 token/s|有cache72.40 token/s|3.001x，+200.15%|
|同上|生成耗时mean±sd|10.6133±0.4980秒|3.5360±0.2059秒|−66.68%|
|同上|TTFT mean|38.24ms|40.82ms|+2.58ms；未稳定改善|
|同上|TPOT mean|41.47ms|13.71ms|约−66.95%|
|GQA结构统计|Attention单层含Q/K norm|MHA2,359,488|GQA1,769,664|−24.998%|
|GQA结构统计|全模型参数|68,630,784|63,912,192|−6.875%|
|GQA理论+真实SFT tensor验证|B1/S512/FP32逻辑KV|MHA24MiB（理论）|GQA12MiB（实测tensor与理论相符）|−50%；不是整机/峰值显存|
|能力评测A|指令遵循|0/21|0/21|0pp|
|能力评测A|完整JSON合规|0/21|0/21|0pp|
|能力评测A|Prompt复述|2/140，1.43%|38/140，27.14%|+25.71pp|
|能力评测A|重复输出|123/140，87.86%|24/140，17.14%|−70.71pp|
|能力评测A|异常并集|126/140，90.00%|52/140，37.14%|−52.86pp|

吞吐按平均耗时倒数聚合，逐次tokens/s均值另存，避免混淆。MPS全6组加速1.20–3.00x。logits最大绝对差≤9.30e-6、6组完整greedy输出一致。TTFT波动高，不宣传首token加速。未实测峰值设备内存。

严格短答的知识/阅读/逻辑等类别也均0/21。它们同时要求内容与形式；不能理解成模型完全无知识。例：SFT回答“1+1等于2。”未按要求只输出“2”，仍记0；另有“3+4等于12。”等实际错误。保留所有失败，不用关键词命中改分。

B输入tokens逐条相同，仅18条：重复83.33%→66.67%、异常88.89%→77.78%，差值区间均跨零。A与B不混合，不能只用A宣称SFT权重带来全部改善，也不能将差异归因Loss Mask。

## 4. 结论及简历边界

最适合写入简历的是可复现的KV性能对照、GQA结构统计、双T4 Pretrain/SFT复现、规则评测框架。能力指标可以作为诊断发现，但要同时披露复述恶化、严格正确率未提升和自建集/模板局限，不建议单独突出“异常降低58.73%”而隐去其他结果。

原三条简历核查：

1. Decoder-only、RoPE、RMSNorm、GQA、KV Cache为上游已有实现。可以描述复现与分析；当前GQA repeat_kv 的expand后reshape实际另分配storage，删去“该操作直接降低显存”的说法。
2. Notebook/日志支持双T4 FP16 Pretrain+SFT、DDP、Pretrain累积8/SFT1。没有Warmup。Assistant Loss Mask是上游实现，无个人修改证据；实测仍存在复述，不能写“已调整并解决”。
3. DPO/GRPO只有源码，没有本地训练证据。原GRPO奖励并非严格标签成对闭合验证，也无个人修改和reward hacking修复记录。暂不将偏好训练成果写入简历。

阶段性项目表述建议（不是完整简历重写）：

- 基于MiniMind复现63.91M Decoder-only语言模型，在Kaggle双T4完成FP16预训练与全参数SFT，核验权重、训练配置和完整末步记录。
- 构建MPS KV Cache对照实验，6组长度、每组5次重复并验证输出一致；256输入/256生成时吞吐24.12→72.40 token/s、耗时降低66.68%。
- 交叉验证GQA/MHA/MQA参数和缓存公式：当前GQA相对同配置MHA的Attention参数减少约25%、模型参数减少6.88%、理论原生KV缓存减少50%；搭建200条中文诊断集与可复用规则评测/断点续评框架。

## 5. 后续建议（只建议，未执行任务08）

优先复核题干复述、短答变长解释、简单算术错误、JSON转无关代码、Pretrain机械循环。先检查label边界、EOS学习和数据/模板匹配，再考虑新增训练。

Loss Mask消融值得做，但必须固定此基线并验证实际mask覆盖，不能预设它能解决问题。混合精度效率对照可在后续Kaggle用相同batch/长度/精度可用性测训练吞吐、内存与稳定性；本阶段没有训练效率结论。DPO/GRPO暂后置：当前基础正确率和格式遵循很弱，先判断数据/目标与基础SFT问题，避免把强化学习当通用修复。

## 6. 文件、复现与验证

- 环境：environment.md、requirements-local.txt、requirements-local.lock.txt。
- 审查：source_review.md；权重/日志：weights_and_training.md。
- 性能：kv_cache_report.md、results/kv_mps_v1/（60次raw、summary、correctness、manifest、两图）。
- 结构：gqa_analysis.md、results/gqa/（参数、缓存理论、真实SFT cache、图）。
- 评测：evaluation_protocol.md、model_evaluation_report.md、固定dataset/eval_v1.jsonl、experiments配置及框架。
- 全量输出：results/eval_{A,B}_{pretrain,sft}/；对比表、图与案例：results/comparison_{A,B}/。
- 日志曲线/逐点CSV：results/training/；哈希：asset_manifest.json；交叉核验：asset_crosscheck.json。
- 20项pytest全部通过，pip check通过，原始core目录git diff为空。保存结果重新评分/聚合、样本覆盖、B同token、benchmark重复数与正确性检查全部通过；证据results/tests.xml、artifact_validation.json。
- 正式SFT评测命令原目录重跑后未增加/重复样本，测试还模拟中断后仅补缺失行。没有其他原有tests套件。
- 完整新增/修改文件与用途见file_inventory.md；全部主要复现命令见reproduce.md。

计算任务无剩余阻塞。Git交付存在认证阻塞：`git push -u origin resume-optimization` 返回 `fatal: could not read Username for 'https://github.com': Device not configured`。本地提交完整保留，master未改、没有强推；现有GitHub连接器未提供推送本地Git对象历史的接口，未用重新生成远端提交的方式改变实验commit来源。需在Mac配置Git凭据后重试上述push命令，无需把Token发到对话。

局限包括无训练语料哈希、历史初始化权重无保存时hash证明、轻量模板诊断集非标准Benchmark、严格形式评分与截断影响、MPS时延有波动、未测峰值显存。训练单元耗时证据支持5h14m29s/3h12m31s，不能称纯GPU计算时间。所有原始权重与Notebook留本地，不上传公共仓库。
