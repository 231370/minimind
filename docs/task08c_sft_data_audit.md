# 任务08C：SFT语料与Loss Mask审计

公开数据固定版本 `312afb4f76391145c6902f765bb51691c09a12f5`，文件sft_t2t_mini.jsonl、大小1739201170字节。来源：[Hugging Face公开文件](https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/sft_t2t_mini.jsonl)。2026-12-14获取；本地及缓存无原语料。16等字节区间各用seed808随机选1.5MiB窗口，共24MiB，丢弃两端残行，合并打乱后保留10000条。样本SHA256 `9bad1d58e258cc54e9ea5b0ba566b419255947a3498abbf9045594bc0caf2948`。每个窗口偏移/哈希见source.json；原始样本与窗口仅在ignored .cache/task08，不提交。

这不是全文件均匀行抽样：相邻行相关、长行略低抽中率，不能给总体无偏置信区间。公开版本无法验证与历史Kaggle语料一致；历史无数据哈希，因此以下不能当历史训练集精确分布，更不能据此单独归因当前权重。无需下载1.74GB完整语料。

真实Tokenizer及原始SFTDataset.create_chat_prompt/generate_labels/__getitem__全部复用；真实constructor特征schema+32项getitem交叉验证通过。依赖datasets3.6.0原venv缺失，本次安装历史版本并保存requirements-task08.lock.txt。每条seed808+index，先预处理一次保存prompt哈希和增强决策，再共用到256/512/768，消除随机增强差异。模型内部shift一次、CE ignore_index=-100，与手算shifted loss相等。原训练源码未改。

|长度|截断样本/10000|Assistant内容/结束标记截断（正文截断）|EOS保留/12561|有效监督Token|占非PAD可预测位置|占全部可预测位置|PAD监督|User/System监督|全ignore样本|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|256|8697 (86.97%)|8697（8679）|2057 (16.38%)|1,946,012|80.91%|76.31%|0|0|24|
|512|4381 (43.81%)|4381（4335）|7641 (60.83%)|3,717,776|88.36%|72.75%|0|0|0|
|768|519 (5.19%)|519（511）|11983 (95.40%)|4,215,911|89.34%|54.97%|0|0|0|

EOS保留以截断前所有Assistant结束Token为分母（多轮会多于样本数）；EOS+换行匹配12561/12561。Token位置0不参与监督，统计均采用labels[1:]。多轮每个Assistant均应监督；基于角色区间的Assistant轮数和至少一个Token仍被监督的轮数见summary.json。丢掉整轮与丢尾部不同，不能把轮保留率当完整EOS率。末尾EOS被保留而换行被截断的样本仍监督EOS，不构成PAD泄漏。

|语料分布指标|计数/10000或Token|
|---|---:|
|turns|sum=12561，mean=1.2561，p50=1，p90=2|
|user_tokens|sum=335521，mean=33.5521，p50=24，p90=70|
|assistant_tokens|sum=3025899，mean=302.5899，p50=321，p90=534|
|full_tokens|sum=4788035，mean=478.8035，p50=488，p90=705|
|short_reply|sum=209，mean=0.0209，p50=0，p90=0|
|long_reply|sum=7485，mean=0.7485，p50=1，p90=1|
|code|sum=741，mean=0.0741，p50=0，p90=0|
|json_like|sum=10，mean=0.0010，p50=0，p90=0|
|instruction_like|sum=548，mean=0.0548，p50=0，p90=0|
|echo_like|sum=3338，mean=0.3338，p50=0，p90=1|
|system|sum=0，mean=0.0000，p50=0，p90=0|
|empty_think|sum=7149，mean=0.7149，p50=1，p90=1|
|nonempty_think|sum=3479，mean=0.3479，p50=0，p90=1|
|tool|sum=0，mean=0.0000，p50=0，p90=0|

单轮8777/10000（87.77%），多轮1223/10000（12.23%）；重复额外样本35/10000。Assistant content长度不包含独立reasoning_content，后者均值119.16Token，完整序列包含它与模板。原始system为0条，预处理添加的10种system频次另存supplement.json。empty/nonempty think按渲染文本含有标签判断，可在多轮共现；不是精确训练Token标签比例。


短答定义为Assistant原始content合计≤16Token，长答≥128Token；两者非互补，且不含reasoning。代码用代码围栏/def/import/function；JSON用json围栏或开头括号；指令用只输出/格式/提取等词；Echo用User连续12字符出现在Assistant content。这些均为启发式，有漏检、误检：代码不等于不能遵循指令，JSON比例不含所有嵌入结构，Echo可能是合理引用。长解释分布与当前任务不匹配有数据支持，但无法证明历史训练语料完全相同或这是唯一原因。

边界测试逐Token表token_table.csv：含位置、ID、解码、角色、原label、是否参与loss、该位置logits实际预测的labels[i+1]、独立角色参考label。覆盖正常单轮/system/多轮、空/非空think、正常EOS、Assistant截断、EOS后换行被截断、User-only/all-ignore、padding、User字面角色标记、Assistant字面EOS、工具调用、空列表/缺role异常，以及前导空格换行。

真实缺陷分三类：

1. 缺失EOS的短序列会使原扫描器一直监督到max_length，PAD泄漏。合成length128例108个PAD被监督；正常超长截断已填满长度，不再补PAD。本次真实三个长度PAD监督均0，所以不能把PAD泄漏作为主因。
2. 内容中出现字面角色/结束标记可欺骗字符串Token扫描，合成User中Assistant标记误监督4Token，Assistant字面EOS可提前结束监督。真实样本未发现对应User/System误监督，发生率不能超出样本推断；候选不声称完整修复注入边界。
3. **真实发生的分词边界问题**：当空think被移除且Assistant内容以空格/换行开头时，header最后换行与正文空白合并为Token，固定bos_id匹配失败，漏掉该轮监督。512长5/10000样本（0.05%），漏305Token，仅占原有效监督的0.0082%；768同5样本漏439Token；256这些轮尚在截断后未出现。不是User/PAD污染，是监督遗漏。5个记录的索引、哈希与Token差异见supplement.json，候选在真实语料只改变这5条，其余9995条完全一致。

独立候选mask_candidate.py：按真实有效长度屏蔽PAD；在header换行发生BPE合并时补回该轮body/EOS监督；全ignore返回None让调用者跳过。未接入trainer、未修改原Dataset或模型；不是完整安全标记解析器，任务09若采用仍应过滤特殊标记注入与异常结构。candidate_corpus.json：有效label3,717,776→3,718,081（+305）。candidate_verification.json验证正常样本label/loss完全不变；异常缺EOS与前导空白样本前向loss有限；原all-ignore平均CE产生NaN，候选显式跳过，未做backward或参数更新。loss下降仅反映目标集合改变，不能当能力提升。

结论：确认真实小缺陷，但发生率不足以支持将Loss Mask作为主要优化方向；可能局部减少EOS监督，不能解释全局EOS低终止率。512截断使近四成EOS丢失更有量级意义，但依然只对当前公开抽样成立。后续优先短答/格式/基础内容数据，清理前导空白或经过本次测试的独立候选；不建议花主要预算做Mask消融。只有后续训练语料扫描发现明显更高发生率，才值得等预算、等数据消融。
