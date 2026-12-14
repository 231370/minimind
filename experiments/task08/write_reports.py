"""Generate tables from saved observations; conclusions are authored, not model API judged."""
import json
from pathlib import Path
from experiments.common import dump,sha256
R=Path('results/phase2');B=R/'task08b_inference';C=R/'task08c_data_audit';A=R/'task08a_badcase'
def read(p):return json.loads(p.read_text())
def pct(v):return f'{100*v:.2f}%'
def main():
 a=read(A/'summary.json');b=read(B/'aggregate_v2.json');c=read(C/'summary.json');sup=read(C/'supplement.json');src=read(C/'source.json')
 # 08A
 out=['# 任务08A：Bad Case 与独立诊断集\n','执行日期：2026-12-14（Asia/Shanghai）。只读分析全部316条历史记录，A各140、B各18，分开统计；不改v1评分或结果。逐条输出、内容状态及依据见 `results/phase2/task08a_badcase/classified.jsonl`、`classification.csv`、`manual_reviews.json`。自动与人工式审阅并用，uncertain不计正确；历史记录人工判断不能用于后续策略间直接比较。\n', '|协议/权重|N|确认内容正确|明确内容错|uncertain|严格正确|重复|Echo|长度上限|EOS|完整输出种类|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name,v in a.items():
  m=v['summary'];out.append('|'+name+'|'+str(m['n'])+'|'+ '|'.join(str(m[k]['k']) for k in ['content_correct','content_wrong','content_uncertain','strict','repetition','prompt_echo'])+'|'+str(m['flags']['length_cap']['k'])+'|'+str(m['eos']['k'])+'|'+str(m['unique_outputs'])+'|')
 out+=['\n比例均用对应协议/模型全体为分母；JSON子类为21/3条，任务分布见summary.json的by_task。内容正确是保守下界，不能把uncertain都当错，更不能当对。全部样本多标签；总数不要求相加为N。\n','|错误标签|A Pretrain 数量/140|A SFT 数量/140|B Pretrain 数量/18|B SFT 数量/18|','|---|---:|---:|---:|---:|']
 for flag in a['A_sft']['summary']['flags']:
  out.append('|'+flag+'|'+ '|'.join(f"{a[g]['summary']['flags'][flag]['k']} ({100*a[g]['summary']['flags'][flag]['k']/a[g]['summary']['n']:.2f}%)" for g in ['A_pretrain','A_sft','B_pretrain','B_sft'])+'|')
 out+=['\n不同任务的错误分布（A SFT；全量矩阵在JSON）：\n','|任务|N|Echo|重复|内容正确/uncertain|','|---|---:|---:|---:|---:|']
 for task,m in a['A_sft']['by_task'].items():out.append(f"|{task}|{m['n']}|{m['prompt_echo']['k']}|{m['repetition']['k']}|{m['content_correct']['k']}/{m['content_uncertain']['k']}|")
 out+=['\n共现按样本交集计数，不作因果解释。全标签两两交集见summary.json；A SFT的主要交集：\n']
 for pair in ['prompt_echo & mechanical_repetition','mechanical_repetition & length_cap','json_syntax_error & length_cap','correct_content_wrong_format & length_cap']:
  out.append(f"- {pair}：{a['A_sft']['cooccurrence'].get(pair,0)}条。")
 out+=['''
验证结果与案例：

- SFT A的21条JSON确实只有4种完整生成结果，全部JSON语法不合规；常见模式是讲解Java/Python的json模块并生成name/age/city示例。这是跨输入模式坍缩的直接观察，不等于证明训练数据存在相同固定答案。
- SFT A阅读Echo为14/21（66.67%），其他任务24/119（20.17%）。v1使用连续12个规范化字符检测，长阅读题天然更容易触发，不能完全归因模型偏好。B阅读无Echo，但仅3条且模板不同。
- Pretrain A的123条重复样本共有7872个生成Token，Token337（冒号）占3623个、46.02%；Top6合计72.75%。循环集中在冒号、换行、答案等少数Token/短语，完整Token频次见pretrain_repeated_tokens.json。
- SFT A确认内容正确14/140（10%），全部不满足严格要求：robustness-001的“1+1等于2。”；knowledge-027正确回答李白但附诗；reading-019回答8本书但泄漏think结束标签。不能称“大量内容都正确”：101条仍uncertain，且明确错25条。
- 失败：logic-004输出“3+4等于12。”；knowledge-021称1米1000厘米；robustness-036虽先说1+1=2，却随后说2+1=4，内容判错。不能凭包含正确数字计分。
- 部分成功：reading-022描述9本书符合事实但未按要求只给数字。严格成功案例为0，应如实保留零结果。

指标定义：v1 strict完整字符串规范化比较/JSON类型敏感结构比较保持不变；内容判断另列correct/wrong/uncertain。每次原始output_form为完整答案/JSON语法代理，不能当成纯形式指标。另增form.py独立语法指标：JSON完整parse、明确数字要求的纯数字串、英文转大写的纯A-Z串；与内容分离，即错误数字999也可形式通过。其余语义短答无法可靠解析，标记uncovered，未冒充精确形式评分。此指标在推理后独立补充，未参与策略选择；历史四组均0/63，另外77条未覆盖。JSON语法单独完整parse，结构内容必须与预设答案类型、键、值一致。指令遵循只在instruction题分母内用strict代理，不能解释为独立人工意图评分。异常继续沿用v1并集；泄漏、空输出、无EOS、截断另列。unfinished是末尾标点启发式，不证明语义未完成；no_eos_observed不证明EOS学习缺陷。over_explanation与unrelated是审阅/模式启发式标签，零表示未检出，不能解释成没有。跨输入相同输出同时给出(N-unique)/N及重复簇成员/N；相似输出采用≥24字符、SequenceMatcher≥0.85，仅作诊断，不是语义聚类。

v2固定120条，30个模板族、每族4条有意义对照，开发/保留各15族60条。涵盖知识、计算、复制/短答、提取、转换、JSON、开放问答、终止；非数字替换堆量。种子808；构建脚本build_v2.py，哈希见v2_manifest.json。与v1完全重复0条，字符相似度≥0.75的近似重复0条；这种检查不能保证语义零重合。开发/保留按模板族分割，但题型概念仍共享，非标准Benchmark。输入敏感性预先成对：changed-output与both-correct同时报告，变化本身不代表理解。

本次v2只推理开发集56条封闭题和4条开放题，60条保留集无模型输出。开放题仅按相关性、事实、清晰度、完整性逐条人工评价（open_review.json），不纳入strict自动分母：刷牙/补水回答明显偏题，肥皂回答先相关后错误，植物回答可见部分基本正确但重复且截断。后续任务09必须排除保留题、答案及整个保留模板族直接变体，不能把构建脚本当训练题源。
''']
 Path('docs/task08a_badcase_analysis.md').write_text('\n'.join(out))
 # 08B
 out=['# 任务08B：推理策略与模板对照\n','所有推理eval+inference_mode，真实SFT权重、FP32、CPU4线程、KV Cache；没有API或训练。先有6类开发Smoke与原生/独立/cache验证，再正式单因素。设备probe CPU三次64Token约0.32秒；当前沙箱MPS报不可用，未声称测得MPS性能。初始开发CPU已可运行，MPS复核probe在本阶段稍后执行。\n','实现核验：BOS=1，EOS=2，PAD/UNK=0；add_bos/add_eos均false，默认tokenization与显式false一致，未重复添加特殊Token。C0最后是Assistant header+空think后开始生成；训练80%概率移除空think。只解码新增Token，移除末尾EOS后评分；EOS即时停止，cap另计。真实权重Smoke验证新Greedy=旧Greedy=原生generate=无Cache逐Token相同，Sampling也与原生在同seed相同。历史140条baseline重新推理，生成Token及文本140/140与v1完全一致：未发现需要纠正v1的实现缺陷。\n','官方交互temperature=.85、top_p=.95、penalty=1，top_k继承原生默认50；与提示预期一致。C0官方模板；C1去空think；C2+C0通用system；C3+C1同system；C4“问题：…\\n答案：”。固定system取原预处理候选“你是一个可靠的AI，请给出准确的回答。”，不含答案暗示。每条保存rendered_prompt/input_ids。B3/B4惩罚全部历史，可能压制复制及JSON字段；B6仅惩罚已生成Token，预先依据该风险补充。\n','下表内容正确为固定自动规则确认的保守下界，各策略一致；未自动确认的均uncertain，不是实际内容都错。08A历史人工额外确认14条与本表baseline自动确认6条不能混用。所有strict、instruction与JSON正确率均为0；完整分母见aggregate_v2.json。\n','|开发组 N=60|确认内容正确|重复|Echo|异常|EOS|cap|平均Token|推理秒|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name,m in b['experiments'].items():
  if not name.startswith('dev_'):continue
  out.append(f"|{name[4:]}|{m['content_correct']['k']}/60|{pct(m['repetition']['rate'])}|{pct(m['prompt_echo']['rate'])}|{pct(m['abnormal']['rate'])}|{pct(m['eos']['rate'])}|{pct(m['cap_rate'])}|{m['mean_tokens']:.2f}|{m['total_s']:.2f}|")
 out+=['\nB1/B2只有长度128/256改变；其余全部64。B3=history1.1，B4=history1.2，B5官方Sampling三seed，B6=generated1.2。B5按seed全部计分：\n','|指标|三seed均值|样本标准差|范围|','|---|---:|---:|---:|']
 for k,v in b['sampling'].items():out.append(f"|{k}|{pct(v['mean'])}|{pct(v['sd'])}|{pct(v['min'])}–{pct(v['max'])}|")
 out+=['\n策略冻结：selection.json在最终测试前写入，固定baseline/B6/C4/C4+B6四组；不做全组合。B6保持开发2条内容确认并把重复12→0，但EOS9→6；C4内容2→6却重复12→37；组合内容6、重复20、EOS39、空3。此处“最佳”仅指有限候选按优先级挑选的诊断候选，未认定整体有效。推荐默认仍保留官方baseline。\n','|历史测试 N=140|内容确认|严格/指令/JSON|重复|Echo|异常|EOS|空|cap|平均Token|秒|','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name in ['baseline','decode','template','combined']:
  m=b['experiments']['test_'+name]
  out.append(f"|{name}|{m['content_correct']['k']}/140|0/140；0/21；0/21|{pct(m['repetition']['rate'])}|{pct(m['prompt_echo']['rate'])}|{pct(m['abnormal']['rate'])}|{pct(m['eos']['rate'])}|{m['empty']['k']}|{pct(m['cap_rate'])}|{m['mean_tokens']:.2f}|{m['total_s']:.2f}|")
 out+=['\n主要配对差异（候选减baseline；百分点；相对变化以baseline非零为分母）：\n','|策略/指标|新增/减少阳性样本|绝对pp|相对变化|配对bootstrap95% pp|','|---|---:|---:|---:|---|']
 for name,pm in b['paired'].items():
  for key,v in pm.items():
   out.append(f"|{name}/{key}|{v['gained']}/{v['lost']}|{v['delta_pp']:+.2f}|{pct(v['relative_change']) if v['relative_change'] is not None else '无定义'}|{v['paired_bootstrap95_pp'][0]:+.2f}～{v['paired_bootstrap95_pp'][1]:+.2f}|")
 out+=['''
这些区间来自固定2000次、seed808的样本级配对bootstrap；模板相关性可能使区间偏窄。strict差值区间[0,0]仅表示未观察到任何配对成功，不能证明真实效果恰好为零；单组0/140的Wilson上界2.67%。历史测试已在阶段一分析，不是独立盲测。配置在dev冻结，历史测试只做一次有限最终对照，未再回头调参。

B6把重复24→4（−14.29pp，相对−83.33%），异常52→40（−8.57pp），同时Echo38→39、内容确认6→6、严格0→0。可以报告“抑制机械重复”，不能称整体任务正确率改善。生成Token几乎不变，成本没有收益。C4与组合虽内容确认6→14，但新增14、丢失6，配对区间触零，重复、空回答和输出坍缩更差；不能只宣传EOS提升51.43pp。

v2开发补充：baseline/组合均strict0/56、内容自动确认0/56、JSON0/8。组合重复16→18、异常20→35、空0→17，EOS0→36。28个预定义对照对中，baseline输出变化27/28、组合13/28；both-correct均0/28。组合大量空答降低输入敏感性，否决其默认应用。v2保留集没有结果。

典型改善/退化逐条见各samples.jsonl：baseline在robustness-036生成正确首句后出现错误算式，B6抑制后续机械循环但不自动获得内容分；C4对阅读数量题能直接给出“小红有3本书。”，仍不满足纯数字。C4系列对复制短词任务常输出空白或冒号循环；这类退化不能用更短时延和高EOS率抵消。paired结果记录所有新增与丢失的数量，不挑最佳seed或样本。

Teacher Forcing：固定开发集5类各前3条，共15条，5种模板=75组；答案形式事先来自数据标准答案，JSON采用紧凑序列化，不按结果选择有利表达。分别tokenize prompt/answer，并验证拼接等于整体tokenization，避免边界合并；next-token位置为prefix_len+j−1，多Token均计NLL，结束后在最后答案Token的logits读EOS。不合边界应保存error并跳过。本次75组均通过。每Token概率、rank、top5/50、完整答案mean NLL、EOS及6个重复轨迹逐Token概率全保存teacher_forcing.json。分布诊断不是自由生成正确率。
''','|模板|首Token概率均值|首rank中位|答案mean NLL|答案后EOS概率均值|EOS rank中位|首Token进Top50/15|','|---|---:|---:|---:|---:|---:|---:|']
 tf=read(B/'teacher_forcing.json')['rows']
 import numpy as np
 for t in ['C0','C1','C2','C3','C4']:
  rr=[r for r in tf if r['template']==t and 'error' not in r];out.append(f"|{t}|{np.mean([r['first_probability'] for r in rr]):.6f}|{np.median([r['first_rank'] for r in rr]):.0f}|{np.mean([r['mean_nll'] for r in rr]):.4f}|{np.mean([r['eos_probability'] for r in rr]):.4f}|{np.median([r['eos_rank'] for r in rr]):.0f}|{sum(r['first_rank']<=50 for r in rr)}/15|")
 out+=['''
正确答案首Token常不在top50，Sampling未稳定救回任务；“模型全都会，只是Greedy选择错”不获支持。部分简单算术可自由生成正确内容但格式错，说明能力不全为零。标准答案后EOS不是零概率，却常非top1，无法由cap单独推断EOS监督缺陷；C4 EOS概率提高与空输出、固定模式共同发生。去空think的NLL更高、无正确率收益，排除“仅去标签即可修复”的强假设；不代表训练/推理分布差异无影响。

Pretrain补充使用每类1条开发题共6条，比较C4问答/BOS+原文/原文，以及6条自然文本续写。C4与SFT对应题输入Token相同；A各自正常模板对照不相同，不能将变化全归于权重。6条自然续写均退化成末字符循环（叶子→子子、三角形是→是是、小猫→猫猫等）；没有自然续写正确率定义，未强行打strict分。少量probe不足以描述整个Pretrain语料能力，但退化不只限于问答式输入。原始所有输出保留。

成本与统计边界：耗时为每次真实推理单次墙钟，部分语料审计/测试同时运行，且无交替重复设计；只能作为运行成本记录，不能当严格推理加速Benchmark。阶段一MPS性能不移植到本实验。独立summary修正了新增诊断聚合中“JSON结构分母仅计可parse样本”的问题：aggregate_v2.json统一采用全部JSON请求，invalid syntax也算结构失败；原始每次metrics.json保留并注明弃用其json_correct条件分母。v1评分与历史结果不受影响。自动内容判断窄、uncertain多，策略差异只提供证据下界，需后续独立集及人工复核；没有宣称稳定的全面能力提升。
''']
 Path('docs/task08b_inference_optimization.md').write_text('\n'.join(out))
 # 08C
 out=['# 任务08C：SFT语料与Loss Mask审计\n',f"公开数据固定版本 `{src['revision']}`，文件sft_t2t_mini.jsonl、大小{src['file_size']}字节。来源：[Hugging Face公开文件]({src['source']})。2026-12-14获取；本地及缓存无原语料。16等字节区间各用seed808随机选1.5MiB窗口，共24MiB，丢弃两端残行，合并打乱后保留10000条。样本SHA256 `{src['sample_sha256']}`。每个窗口偏移/哈希见source.json；原始样本与窗口仅在ignored .cache/task08，不提交。\n",'这不是全文件均匀行抽样：相邻行相关、长行略低抽中率，不能给总体无偏置信区间。公开版本无法验证与历史Kaggle语料一致；历史无数据哈希，因此以下不能当历史训练集精确分布，更不能据此单独归因当前权重。无需下载1.74GB完整语料。\n','真实Tokenizer及原始SFTDataset.create_chat_prompt/generate_labels/__getitem__全部复用；真实constructor特征schema+32项getitem交叉验证通过。依赖datasets3.6.0原venv缺失，本次安装历史版本并保存requirements-task08.lock.txt。每条seed808+index，先预处理一次保存prompt哈希和增强决策，再共用到256/512/768，消除随机增强差异。模型内部shift一次、CE ignore_index=-100，与手算shifted loss相等。原训练源码未改。\n','|长度|截断样本/10000|Assistant内容/结束标记截断（正文截断）|EOS保留/12561|有效监督Token|占非PAD可预测位置|占全部可预测位置|PAD监督|User/System监督|全ignore样本|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for length,m in c['lengths'].items():out.append(f"|{length}|{m['truncated']} ({m['truncated']/100:.2f}%)|{m['assistant_truncated']}（{m['assistant_body_truncated']}）|{m['eos_retained']} ({100*m['eos_retained']/m['eos_total']:.2f}%)|{m['supervised']:,}|{100*m['supervised']/m['nonpad']:.2f}%|{100*m['supervised']/(10000*(int(length)-1)):.2f}%|{m['pad_supervised']}|{m['user_system_supervised']}|{m['zero_supervision']}|")
 out+=['\nEOS保留以截断前所有Assistant结束Token为分母（多轮会多于样本数）；EOS+换行匹配12561/12561。Token位置0不参与监督，统计均采用labels[1:]。多轮每个Assistant均应监督；基于角色区间的Assistant轮数和至少一个Token仍被监督的轮数见summary.json。丢掉整轮与丢尾部不同，不能把轮保留率当完整EOS率。末尾EOS被保留而换行被截断的样本仍监督EOS，不构成PAD泄漏。\n','|语料分布指标|计数/10000或Token|','|---|---:|']
 for key in ['turns','user_tokens','assistant_tokens','full_tokens','short_reply','long_reply','code','json_like','instruction_like','echo_like','system','empty_think','nonempty_think','tool']:
  d=c['distribution'][key];out.append(f"|{key}|sum={d['sum']}，mean={d['mean']:.4f}，p50={d['p50']:.0f}，p90={d['p90']:.0f}|")
 out+= [f"\n单轮{suppct(sup,'single_turn')}，多轮{suppct(sup,'multi_turn')}；重复额外样本{c['duplicate_excess']}/10000。Assistant content长度不包含独立reasoning_content，后者均值{sup['reasoning_tokens_mean']:.2f}Token，完整序列包含它与模板。原始system为0条，预处理添加的10种system频次另存supplement.json。empty/nonempty think按渲染文本含有标签判断，可在多轮共现；不是精确训练Token标签比例。\n",'''
短答定义为Assistant原始content合计≤16Token，长答≥128Token；两者非互补，且不含reasoning。代码用代码围栏/def/import/function；JSON用json围栏或开头括号；指令用只输出/格式/提取等词；Echo用User连续12字符出现在Assistant content。这些均为启发式，有漏检、误检：代码不等于不能遵循指令，JSON比例不含所有嵌入结构，Echo可能是合理引用。长解释分布与当前任务不匹配有数据支持，但无法证明历史训练语料完全相同或这是唯一原因。

边界测试逐Token表token_table.csv：含位置、ID、解码、角色、原label、是否参与loss、该位置logits实际预测的labels[i+1]、独立角色参考label。覆盖正常单轮/system/多轮、空/非空think、正常EOS、Assistant截断、EOS后换行被截断、User-only/all-ignore、padding、User字面角色标记、Assistant字面EOS、工具调用、空列表/缺role异常，以及前导空格换行。

真实缺陷分三类：

1. 缺失EOS的短序列会使原扫描器一直监督到max_length，PAD泄漏。合成length128例108个PAD被监督；正常超长截断已填满长度，不再补PAD。本次真实三个长度PAD监督均0，所以不能把PAD泄漏作为主因。
2. 内容中出现字面角色/结束标记可欺骗字符串Token扫描，合成User中Assistant标记误监督4Token，Assistant字面EOS可提前结束监督。真实样本未发现对应User/System误监督，发生率不能超出样本推断；候选不声称完整修复注入边界。
3. **真实发生的分词边界问题**：当空think被移除且Assistant内容以空格/换行开头时，header最后换行与正文空白合并为Token，固定bos_id匹配失败，漏掉该轮监督。512长5/10000样本（0.05%），漏305Token，仅占原有效监督的0.0082%；768同5样本漏439Token；256这些轮尚在截断后未出现。不是User/PAD污染，是监督遗漏。5个记录的索引、哈希与Token差异见supplement.json，候选在真实语料只改变这5条，其余9995条完全一致。

独立候选mask_candidate.py：按真实有效长度屏蔽PAD；在header换行发生BPE合并时补回该轮body/EOS监督；全ignore返回None让调用者跳过。未接入trainer、未修改原Dataset或模型；不是完整安全标记解析器，任务09若采用仍应过滤特殊标记注入与异常结构。candidate_corpus.json：有效label3,717,776→3,718,081（+305）。candidate_verification.json验证正常样本label/loss完全不变；异常缺EOS与前导空白样本前向loss有限；原all-ignore平均CE产生NaN，候选显式跳过，未做backward或参数更新。loss下降仅反映目标集合改变，不能当能力提升。

结论：确认真实小缺陷，但发生率不足以支持将Loss Mask作为主要优化方向；可能局部减少EOS监督，不能解释全局EOS低终止率。512截断使近四成EOS丢失更有量级意义，但依然只对当前公开抽样成立。后续优先短答/格式/基础内容数据，清理前导空白或经过本次测试的独立候选；不建议花主要预算做Mask消融。只有后续训练语料扫描发现明显更高发生率，才值得等预算、等数据消融。
''']
 Path('docs/task08c_sft_data_audit.md').write_text('\n'.join(out))

def suppct(s,k):return f"{s['counts'][k]}/10000（{s['counts'][k]/100:.2f}%）"
if __name__=='__main__':main()
