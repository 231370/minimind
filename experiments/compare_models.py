import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.common import dump, sha256
from experiments.scoring import aggregate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--pretrain',required=True); p.add_argument('--sft',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    dirs=[Path(a.pretrain),Path(a.sft)]; datasets=[[json.loads(l) for l in (d/'samples.jsonl').read_text().splitlines()] for d in dirs]
    maps=[{r['sample_id']:r for r in ds} for ds in datasets]; ids=sorted(maps[0])
    if set(maps[0])!=set(maps[1]):raise ValueError('Models must have identical sample coverage')
    manifests=[json.loads((d/'manifest.json').read_text()) for d in dirs]
    for key in ['dataset_sha256','generation','split','protocol','device','scorer_sha256','tokenizer_sha256','template_sha256']:
        if manifests[0]['identity'][key]!=manifests[1]['identity'][key]: raise ValueError('Incomparable '+key)
    if manifests[0]['identity']['protocol']=='B':
        assert all(maps[0][i]['input_ids']==maps[1][i]['input_ids'] for i in ids)
    stats=[aggregate(ds) for ds in datasets]; output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    comparisons={}; rng=np.random.default_rng(42)
    for metric,x in stats[0].items():
        y=stats[1][metric]
        if not isinstance(x,dict):
            comparisons[metric]={'pretrain':x,'sft':y,'difference':y-x};continue
        if metric.endswith('_accuracy'):
            cat=metric[:-len('_accuracy')]; selected=[i for i in ids if maps[0][i]['task_type']==cat]; key='score'
        elif metric=='instruction_following': selected=[i for i in ids if maps[0][i]['task_type']=='instruction']; key='score'
        elif metric=='format_compliance': selected=[i for i in ids if maps[0][i]['task_type']=='format']; key='format_compliant'
        else:selected=ids;key=metric
        diffs=np.array([int(bool(maps[1][i][key]))-int(bool(maps[0][i][key])) for i in selected])
        boot=diffs[rng.integers(0,len(diffs),size=(10000,len(diffs)))].mean(1)
        comparisons[metric]={'pretrain':x,'sft':y,'difference_pp':100*(y['rate']-x['rate']),'relative_change_pct':100*(y['rate']/x['rate']-1) if x['rate'] else None,'paired_bootstrap_difference_pp_95':(np.quantile(boot,[.025,.975])*100).tolist()}
    dump(output/'comparison.json',comparisons)
    dump(output/'manifest.json',{'protocol':manifests[0]['identity']['protocol'],'pretrain_results_sha256':sha256(dirs[0]/'samples.jsonl'),'sft_results_sha256':sha256(dirs[1]/'samples.jsonl'),'bootstrap_seed':42,'bootstrap_repeats':10000,'input_tokens_identical':all(maps[0][i]['input_ids']==maps[1][i]['input_ids'] for i in ids)})
    cases=[]
    for cat in sorted(set(r['task_type'] for r in datasets[0])):
        rr=[i for i in ids if maps[0][i]['task_type']==cat]
        for label,predicate in [('sft_success',lambda i:maps[1][i]['score']==1),('sft_failure',lambda i:maps[1][i]['score']==0),('changed',lambda i:maps[1][i]['score']!=maps[0][i]['score'])]:
            found=next((i for i in rr if predicate(i)),None)
            if found:cases.append({'selection':label,'sample_id':found,'task_type':cat,'input':maps[0][found]['input'],'expected':maps[0][found]['expected_output'],'pretrain_output':maps[0][found]['model_output'],'sft_output':maps[1][found]['model_output'],'pretrain_score':maps[0][found]['score'],'sft_score':maps[1][found]['score']})
    dump(output/'cases.json',cases)
    keys=['knowledge_accuracy','instruction_following','format_compliance','reading_accuracy','logic_accuracy','prompt_echo','repetition','abnormal']; fig,ax=plt.subplots(figsize=(11,5)); xx=np.arange(len(keys))
    for j,label in enumerate(['Pretrain','SFT']):ax.bar(xx+(j-.5)*.36,[stats[j][k]['rate']*100 for k in keys],.36,label=label)
    ax.set_xticks(xx,[k.replace('_','\n') for k in keys],fontsize=8); ax.set_ylabel('Rate (%)'); ax.legend(); fig.tight_layout(); fig.savefig(output/'comparison.png'); plt.close(fig)
    lines=['# Pretrain / SFT 对照指标（'+manifests[0]['identity']['protocol']+'）','','|指标|Pretrain k/n (%)|SFT k/n (%)|变化 pp|相对变化 %|配对Bootstrap变化95%区间 pp|','|---|---:|---:|---:|---:|---|']
    for key,v in comparisons.items():
        if 'difference_pp' not in v:continue
        b,c=v['pretrain'],v['sft'];rel='未定义（基线0）' if v['relative_change_pct'] is None else f'{v["relative_change_pct"]:.2f}'
        lines.append(f'|{key}|{b["numerator"]}/{b["denominator"]} ({100*b["rate"]:.2f})|{c["numerator"]}/{c["denominator"]} ({100*c["rate"]:.2f})|{v["difference_pp"]:.2f}|{rel}|{v["paired_bootstrap_difference_pp_95"]}|')
    lines+=['','平均新生成token：'+str(comparisons['average_generated_tokens']),'','各比例单模型Wilson区间见 comparison.json；原始输出与推理失败计数见模型结果目录。']
    (output/'table.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
