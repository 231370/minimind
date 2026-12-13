import argparse
import json
from pathlib import Path
import statistics
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.common import ROOT, dump, metadata, load_model, sha256, tokenizer, greedy

@torch.inference_mode()
def check_logits(model, ids, steps=8):
    # Identical teacher-forced continuation isolates numerical error from argmax branching.
    past=None; diffs=[]
    for i in range(steps):
        a=model(ids if past is None else ids[:,-1:],past_key_values=past,use_cache=True,logits_to_keep=1)
        b=model(ids,use_cache=False,logits_to_keep=1)
        diffs.append((a.logits-b.logits).abs().max().item())
        torch.testing.assert_close(a.logits,b.logits,rtol=1e-3,atol=1e-3)
        ids=torch.cat((ids,a.logits[:,-1].argmax(-1,keepdim=True)),1)
        past=a.past_key_values
    return max(diffs)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weight',required=True); p.add_argument('--device',default='cpu'); p.add_argument('--config',default='experiments/benchmark_config.json'); p.add_argument('--output',required=True); a=p.parse_args()
    output=Path(a.output)
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    cfg=json.loads(Path(a.config).read_text()); m=load_model(a.weight,a.device,dtype=cfg['dtype']); tok=tokenizer()
    base=tok.encode('春天到了，天气温暖。我们一起阅读书籍，学习科学知识。',add_special_tokens=False)
    raw=[]; checks=[]; summary=[]
    for plen in cfg['prompt_lengths']:
        ids=torch.tensor([(base*((plen+len(base)-1)//len(base)))[:plen]],device=a.device)
        diff=check_logits(m,ids)
        for gen in cfg['generation_lengths']:
            if plen+gen>m.config.max_position_embeddings: raise ValueError('Context overflow')
            outputs={}
            for mode in [False,True]:
                for _ in range(cfg['warmup']):
                    outputs[mode],_,_=greedy(m,ids,gen,mode)
            equal=torch.equal(outputs[False],outputs[True])
            checks.append({'prompt':plen,'generation':gen,'max_logit_abs_diff':diff,'greedy_equal':equal})
            if not equal: raise AssertionError('Greedy outputs differ: inspect correctness before timing')
            for rep in range(cfg['repeats']):
                for cache in ([False,True] if rep%2==0 else [True,False]):
                    _,t,_=greedy(m,ids,gen,cache)
                    row={'prompt':plen,'generation':gen,'cache':cache,'repeat':rep,**t}
                    row.update({'tokens_per_s':gen/t['total_s'],'tpot_s':t['decode_s']/(gen-1),'decode_tokens_per_s':(gen-1)/t['decode_s']})
                    raw.append(row)
                    with (output/'raw.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            groups={}
            for cache in [False,True]:
                rows=[r for r in raw if r['prompt']==plen and r['generation']==gen and r['cache']==cache]
                groups[str(cache)]={k:{'mean':statistics.mean(r[k] for r in rows),'std':statistics.stdev(r[k] for r in rows),'min':min(r[k] for r in rows),'max':max(r[k] for r in rows)} for k in ['total_s','tokens_per_s','ttft_s','tpot_s','decode_tokens_per_s']}
            speed=groups['False']['total_s']['mean']/groups['True']['total_s']['mean']
            summary.append({'prompt':plen,'generation':gen,'groups':groups,'speedup':speed,'throughput_increase_pct':(speed-1)*100,'latency_reduction_pct':(1-1/speed)*100})
            print(plen,gen,'speedup',round(speed,3),flush=True)
    dump(output/'summary.json',summary); dump(output/'correctness.json',checks)
    dump(output/'manifest.json',{'environment':metadata(),'config':cfg,'weight_sha256':sha256(a.weight),'model_config':m.config.to_dict(),'input_token_pattern':base,'device':a.device})
    for metric in ['throughput','speedup']:
        fig,ax=plt.subplots()
        for plen in cfg['prompt_lengths']:
            rr=[r for r in summary if r['prompt']==plen]
            if metric=='speedup': ax.plot([r['generation'] for r in rr],[r['speedup'] for r in rr],marker='o',label=f'input={plen}')
            else:
                for cache in ['False','True']:
                    ax.errorbar([r['generation'] for r in rr],[r['groups'][cache]['tokens_per_s']['mean'] for r in rr],yerr=[r['groups'][cache]['tokens_per_s']['std'] for r in rr],marker='o',label=f'input={plen}, cache={cache}')
        ax.set(xlabel='Generated tokens',ylabel='Tokens/s' if metric=='throughput' else 'Speedup (x)'); ax.legend(); fig.tight_layout(); fig.savefig(output/f'{metric}.png'); plt.close(fig)
if __name__=='__main__': main()
