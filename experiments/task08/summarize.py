"""Final aggregation, explicit all-JSON denominator, paired uncertainty and plots."""
import json,random,itertools
from pathlib import Path
from collections import Counter
import numpy as np
from experiments.common import dump,sha256,metadata
from experiments.scoring import wilson
from experiments.task08.form import syntactic_form
ROOT=Path('results/phase2/task08b_inference')

def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def metrics(rows):
    n=len(rows);m={'n':n}
    for key in ['strict','prompt_echo','repetition','abnormal','eos','empty','output_form']:
        k=sum(bool(r[key]) for r in rows);m[key]=dict(k=k,n=n,rate=k/n,wilson95=[max(0,x) for x in wilson(k,n)])
    for key in ['correct','wrong','uncertain']:
        k=sum(r['content_status']==key for r in rows);m['content_'+key]=dict(k=k,n=n,rate=k/n,wilson95=[max(0,x) for x in wilson(k,n)])
    jr=[r for r in rows if r['json_syntax'] is not None]
    for key in ['json_syntax','json_correct']:
        k=sum(bool(r[key]) for r in jr);m[key]=dict(k=k,n=len(jr),rate=k/len(jr) if jr else None)
    ir=[r for r in rows if r['task_type']=='instruction'];m['instruction_following']=dict(k=sum(r['strict'] for r in ir),n=len(ir))
    forms=[syntactic_form(dict(input=r['input'],expected_output=r['expected_output'],rule='json' if r['json_syntax'] is not None else 'exact'),r['model_output']) for r in rows]
    covered=[f for f in forms if f is not None];m['syntactic_form_independent']=dict(k=sum(covered),n=len(covered),uncovered=n-len(covered),rate=sum(covered)/len(covered) if covered else None)
    m['mean_tokens']=np.mean([r['generated_tokens'] for r in rows]);m['total_s']=sum(r['inference_time_s'] for r in rows)
    counts=Counter(r['model_output'] for r in rows);m['duplicate_excess_rate']=(n-len(counts))/n;m['duplicate_member_rate']=sum(x for x in counts.values() if x>1)/n
    m['cap_rate']=sum(r['flags']['length_cap'] for r in rows)/n;m['failures']=sum(bool(r['error']) for r in rows)
    return m

def paired(a,b,key):
    av={r['sample_id']:r for r in a};bv={r['sample_id']:r for r in b};assert av.keys()==bv.keys()
    value=lambda r:r['content_status']=='correct' if key=='content_correct' else r[key]
    d=np.array([int(value(bv[k]))-int(value(av[k])) for k in av]);rng=np.random.default_rng(808)
    boots=np.mean(rng.choice(d,(2000,len(d))),axis=1)
    base=sum(value(r) for r in a)/len(a)
    return dict(n=len(d),gained=int((d>0).sum()),lost=int((d<0).sum()),delta_pp=float(d.mean()*100),relative_change=float(d.mean()/base) if base else None,paired_bootstrap95_pp=(np.percentile(boots,[2.5,97.5])*100).tolist(),limitation='item bootstrap, correlated template families can make this optimistic; diagnostic only')

def main():
    results={};raw={}
    for p in sorted(ROOT.glob('*/samples.jsonl')):
        rows=read(p)
        if p.parent.name=='v2open_manual':continue
        raw[p.parent.name]=rows;results[p.parent.name]=metrics(rows)
    pairs={}
    if 'test_baseline' in raw:
        for name in ['decode','template','combined']:
            if 'test_'+name in raw:pairs[name]={k:paired(raw['test_baseline'],raw['test_'+name],k) for k in ['content_correct','strict','repetition','prompt_echo','abnormal','eos']}
        old=read(Path('results/eval_A_sft/samples.jsonl'));a={r['sample_id']:r for r in old};b={r['sample_id']:r for r in raw['test_baseline']}
        dump(ROOT/'baseline_regression.json',dict(n=len(b),identical_generated_tokens=sum(a[k]['generated_ids']==b[k]['generated_ids'] for k in b),identical_text=sum(a[k]['model_output']==b[k]['model_output'] for k in b)))
    if 'test_baseline' in raw:
        base={r['sample_id']:r for r in raw['test_baseline']}
        with (ROOT/'paired_samples.jsonl').open('w') as f:
            for name in ['decode','template','combined']:
                for r in raw.get('test_'+name,[]):
                    before=base[r['sample_id']];keys=['strict','content_status','repetition','prompt_echo','abnormal','eos','empty','generated_tokens']
                    f.write(json.dumps(dict(candidate=name,sample_id=r['sample_id'],before={k:before[k] for k in keys},after={k:r[k] for k in keys}),ensure_ascii=False)+'\n')
    sensitivity={};v2={s['id']:s for s in read(Path('dataset/eval_v2.jsonl')) if s['split']=='dev'}
    for name,rows in raw.items():
        if not name.startswith('v2dev_'):continue
        groups={}
        for r in rows:groups.setdefault(v2[r['sample_id']]['group'],[]).append(r)
        groups=[g for g in groups.values() if len(g)==2 and g[0]['expected_output']!=g[1]['expected_output']]
        sensitivity[name]=dict(pairs=len(groups),changed=sum(g[0]['model_output']!=g[1]['model_output'] for g in groups),both_strict=sum(all(r['strict'] for r in g) for g in groups),both_content_confirmed=sum(all(r['content_status']=='correct' for r in g) for g in groups))
    sampling={}
    seeds=[results.get('dev_B5_'+str(s)) for s in [17,42,808]]
    if all(seeds):
        for key in ['content_correct','strict','repetition','prompt_echo','eos','abnormal']:
            vals=[m[key]['rate'] for m in seeds];sampling[key]=dict(mean=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)),min=min(vals),max=max(vals))
    dump(ROOT/'aggregate_v2.json',dict(experiments=results,paired=pairs,input_sensitivity=sensitivity,sampling=sampling,note='Corrected JSON structure denominator includes ALL JSON requests, even invalid syntax. Per-run legacy diagnostic metrics had json_correct n=0 for invalid JSON; use this aggregate. No generated text or scores changed.',environment=metadata(),aggregator_sha256=sha256(__file__)))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[n for n in results if n.startswith('dev_')];fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(names));ax.bar(x-.2,[results[n]['content_correct']['rate']*100 for n in names],.4,label='Confirmed content lower bound');ax.bar(x+.2,[results[n]['repetition']['rate']*100 for n in names],.4,label='Repetition');ax.set_xticks(x);ax.set_xticklabels([n[4:] for n in names],rotation=45);ax.set_ylabel('Percent');ax.legend();fig.tight_layout();fig.savefig(ROOT/'development.png');plt.close(fig)
if __name__=='__main__':main()
