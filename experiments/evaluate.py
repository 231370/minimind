"""Unified strict-load evaluator, append-only records and manifest-checked resume."""
import argparse
import json
from pathlib import Path
import torch
from experiments.common import ROOT, DEFAULT_CONFIG, dump, metadata, load_model, sha256, tokenizer, greedy
from experiments.scoring import score, aggregate

def read_dataset(path, manifest):
    if sha256(path)!=manifest['sha256']: raise ValueError('Frozen dataset hash mismatch')
    data=[json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ids=set()
    for s in data:
        for key in ['id','task_type','input','expected_output','rule','split']: assert key in s
        if s['id'] in ids or s['split'] not in ['dev','test'] or s['rule'] not in ['exact','json']: raise ValueError('Invalid sample')
        ids.add(s['id'])
    if len(data)!=manifest['samples']: raise ValueError('Sample count mismatch')
    return data

def prompt_text(tok, sample, model_kind, protocol):
    if protocol=='B' or model_kind=='pretrain':
        return '问题：'+sample['input']+'\n答案：'
    return tok.apply_chat_template([{'role':'user','content':sample['input']}],tokenize=False,add_generation_prompt=True)

def resume_rows(path, manifest, expected):
    if path.exists():
        if json.loads(manifest.read_text())['identity']!=expected: raise ValueError('Resume manifest mismatch')
        rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if len({r['sample_id'] for r in rows})!=len(rows): raise ValueError('Duplicate results')
        return rows
    return []

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weight',required=True); p.add_argument('--kind',choices=['pretrain','sft'],required=True); p.add_argument('--device',default='cpu'); p.add_argument('--dataset',default='dataset/eval_v1.jsonl'); p.add_argument('--dataset-manifest',default='experiments/dataset_manifest.json'); p.add_argument('--model-config',default=str(DEFAULT_CONFIG)); p.add_argument('--generation-config',default='experiments/eval_config.json'); p.add_argument('--split',choices=['dev','test'],default='test'); p.add_argument('--protocol',choices=['A','B'],default='A'); p.add_argument('--pilot',action='store_true'); p.add_argument('--output',required=True); a=p.parse_args()
    cfg=json.loads(Path(a.generation_config).read_text());
    for key,value in {'decode':'greedy','temperature':1.0,'top_k':0,'top_p':1.0,'repetition_penalty':1.0,'scoring_version':'v1'}.items():
        if cfg.get(key)!=value: raise ValueError('Unsupported generation setting: '+key)
    dm=json.loads(Path(a.dataset_manifest).read_text()); data=read_dataset(a.dataset,dm)
    selected=[s for s in data if s['split']==a.split]
    if a.protocol=='B': selected=[s for s in selected if s['id'] in dm['protocol_b_test_ids']]
    if a.pilot:
        if a.split!='dev': raise ValueError('Pilot uses dev only')
        selected=[next(s for s in selected if s['task_type']==c) for c in sorted(set(s['task_type'] for s in selected))]
    dest=Path(a.output); dest.mkdir(parents=True,exist_ok=True)
    identity={'weight_sha256':sha256(a.weight),'model_config_sha256':sha256(a.model_config),'dataset_sha256':dm['sha256'],'generation':cfg,'protocol':a.protocol,'kind':a.kind,'split':a.split,'device':a.device,'sample_ids':[s['id'] for s in selected],
              'scorer_sha256':sha256(ROOT/'experiments/scoring.py'),'runner_sha256':sha256(__file__),'common_sha256':sha256(ROOT/'experiments/common.py'), 'tokenizer_sha256':sha256(ROOT/'model/tokenizer.json'),'template_sha256':sha256(ROOT/'model/tokenizer_config.json')}
    records=dest/'samples.jsonl'; manifest=dest/'manifest.json'; rows=resume_rows(records,manifest,identity)
    if not manifest.exists(): dump(manifest,{'identity':identity,'environment':metadata()})
    done={r['sample_id'] for r in rows}
    m=load_model(a.weight,a.device,a.model_config,cfg['dtype']); tok=tokenizer()
    for index,s in enumerate(selected):
        if s['id'] in done: continue
        text=prompt_text(tok,s,a.kind,a.protocol); ids=tok(text,return_tensors='pt',add_special_tokens=False).input_ids.to(a.device)
        error=None; generated=[]; output=''; timing={'total_s':0.0}
        try:
            out,timing,_=greedy(m,ids,cfg['max_new_tokens'],cfg['cache'],tok.eos_token_id if cfg['stop_eos'] else None)
            generated=out[0].tolist(); output=tok.decode(generated[:-1] if generated and generated[-1]==tok.eos_token_id else generated,skip_special_tokens=False)
        except Exception as e:
            error=f'{type(e).__name__}: {e}'
        scores=score(s,output,eos=bool(generated and generated[-1]==tok.eos_token_id),error=error)
        row={'sample_id':s['id'],'task_type':s['task_type'],'input':s['input'],'expected_output':s['expected_output'],'model_output':output,'rendered_prompt':text,'input_ids':ids[0].tolist(),'generated_ids':generated,'generated_tokens':len(generated),'inference_time_s':timing['total_s'],'model_identifier':a.kind+':'+identity['weight_sha256'],'generation_configuration':cfg,'error':error,**scores}
        with records.open('a') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
        rows.append(row)
        if (index+1)%10==0 or a.pilot: print(f'{a.kind} {a.protocol} {index+1}/{len(selected)} {s["id"]} {len(generated)} tokens',flush=True)
    dump(dest/'metrics.json',aggregate(rows))
    dump(dest/'completion.json',{'requested':len(selected),'recorded':len(rows),'failed':sum(bool(r['error']) for r in rows),'not_executed':sorted(set(s['id'] for s in selected)-{r['sample_id'] for r in rows})})
if __name__=='__main__': main()
