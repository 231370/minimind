"""Resumable, manifest-checked inference only. Explicit dev/holdout guard."""
import json,time,argparse,hashlib
from pathlib import Path
import torch
from experiments.common import tokenizer,load_model,sha256,dump,metadata,sync,greedy
from experiments.evaluate import resume_rows
from experiments.task08.scoring import diagnose,summarize
SYSTEM='你是一个可靠的AI，请给出准确的回答。'
EMPTY='<think>\n\n</think>\n\n'
BASE=dict(template='C0',max_new_tokens=64,temperature=1.,top_k=0,top_p=1.,repetition_penalty=1.,do_sample=False,scope='history',seed=42)
CONFIGS={
 'B0':{},'B1':{'max_new_tokens':128},'B2':{'max_new_tokens':256},
 'B3':{'repetition_penalty':1.1},'B4':{'repetition_penalty':1.2},
 'B5':{'temperature':.85,'top_k':50,'top_p':.95,'do_sample':True},
 'B6':{'repetition_penalty':1.2,'scope':'generated'},
 **{c:{'template':c} for c in ['C1','C2','C3','C4']}}

def render(tok,s,template):
    if template=='C4':return '问题：'+s['input']+'\n答案：'
    if template=='Pbos':return tok.bos_token+s['input']
    if template=='Ptext':return s['input']
    messages=([dict(role='system',content=SYSTEM)] if template in ['C2','C3'] else [])+[dict(role='user',content=s['input'])]
    text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    return text.replace(EMPTY,'') if template in ['C1','C3'] else text

@torch.inference_mode()
def generate(m,ids,cfg,eos):
    # Same ordering as native generate; history/generated penalty scope explicit.
    start=time.perf_counter(); original=ids.shape[1]; past=None; torch.manual_seed(cfg['seed'])
    for _ in range(cfg['max_new_tokens']):
        out=m(ids[:,-1:] if past is not None else ids,past_key_values=past,use_cache=True,logits_to_keep=1)
        logits=out.logits[:,-1,:]/cfg['temperature']
        if cfg['repetition_penalty']!=1:
            seen=torch.unique(ids if cfg['scope']=='history' else ids[:,original:])
            val=logits[:,seen]; logits[:,seen]=torch.where(val>0,val/cfg['repetition_penalty'],val*cfg['repetition_penalty'])
        if cfg['top_k']:
            logits[logits<torch.topk(logits,cfg['top_k'])[0][...,-1,None]]=-float('inf')
        if cfg['top_p']<1:
            sl,si=logits.sort(descending=True); mask=sl.softmax(-1).cumsum(-1)>cfg['top_p'];mask[...,1:]=mask[...,:-1].clone();mask[...,0]=False
            logits[mask.scatter(1,si,mask)]=-float('inf')
        nxt=torch.multinomial(logits.softmax(-1),1) if cfg['do_sample'] else logits.argmax(-1,keepdim=True)
        ids=torch.cat((ids,nxt),1);past=out.past_key_values
        if nxt.item()==eos:break
    sync(ids.device)
    return ids[:,original:],time.perf_counter()-start

def run(m,tok,data,name,cfg,kind='sft',device='cpu',dataset='dataset/eval_v1.jsonl'):
    dest=Path('results/phase2/task08b_inference')/name;dest.mkdir(parents=True,exist_ok=True)
    weight='weights/full_sft_t4_seq512_768.pth' if kind=='sft' else 'weights/pretrain_768.pth'
    identity=dict(config=cfg,weight_sha256=sha256(weight),dataset_sha256=sha256(dataset),ids=[s['id'] for s in data],device=device,dtype='float32',cache=True,kind=kind,runner_sha256=sha256(__file__),scorer_sha256=sha256('experiments/task08/scoring.py'),tokenizer_sha256=sha256('model/tokenizer.json'),template_sha256=sha256('model/tokenizer_config.json'),model_sha256=sha256('model/model_minimind.py'),model_config_sha256=sha256('experiments/model_config.json'))
    path=dest/'samples.jsonl';manifest=dest/'manifest.json';rows=resume_rows(path,manifest,identity)
    if not manifest.exists():dump(manifest,dict(identity=identity,environment=metadata()))
    done={r['sample_id'] for r in rows}
    for s in data:
        if s['id'] in done:continue
        if s['id'].startswith('v2-') and s['split']!='dev':raise ValueError('v2 HOLDOUT LOCKED')
        text=render(tok,s,cfg['template']);ids=tok(text,add_special_tokens=False,return_tensors='pt').input_ids.to(device)
        if ids.shape[1]+cfg['max_new_tokens']>512:raise ValueError('context exceeds historical 512 training range')
        try:
            gen,elapsed=generate(m,ids,cfg,tok.eos_token_id);g=gen[0].tolist();eos=g[-1]==tok.eos_token_id
            r=dict(sample_id=s['id'],task_type=s['task_type'],input=s['input'],expected_output=s['expected_output'],model_output=tok.decode(g[:-1] if eos else g,skip_special_tokens=False),rendered_prompt=text,input_ids=ids[0].tolist(),generated_ids=g,generated_tokens=len(g),inference_time_s=elapsed,eos=eos,error=None,generation_configuration=cfg)
        except Exception as e:
            r=dict(sample_id=s['id'],task_type=s['task_type'],input=s['input'],expected_output=s['expected_output'],model_output='',rendered_prompt=text,input_ids=ids[0].tolist(),generated_ids=[],generated_tokens=0,inference_time_s=0,eos=False,error=repr(e),generation_configuration=cfg)
        r.update(diagnose(s,r));rows.append(r)
        with path.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
    dump(dest/'metrics.json',summarize(rows));dump(dest/'completion.json',dict(requested=len(data),recorded=len(rows),failed=sum(bool(r['error']) for r in rows),not_executed=sorted(set(s['id'] for s in data)-{r['sample_id'] for r in rows})))
    print(name,len(rows),summarize(rows)['strict'],flush=True)
    return rows

@torch.inference_mode()
def smoke(m,tok,data):
    s=data[0];ids=tok(render(tok,s,'C0'),return_tensors='pt',add_special_tokens=False).input_ids
    cfg={**BASE,'max_new_tokens':16}
    a,t=generate(m,ids,cfg,tok.eos_token_id)
    b,_,_=greedy(m,ids,16,True,tok.eos_token_id)
    c,_,_=greedy(m,ids,16,False,tok.eos_token_id)
    native=m.generate(ids,max_new_tokens=16,do_sample=False,temperature=1,top_k=0,top_p=1,eos_token_id=tok.eos_token_id)[:,ids.shape[1]:]
    assert torch.equal(a,b) and torch.equal(a,c) and torch.equal(a,native)
    cfg={**BASE,**CONFIGS['B5'],'max_new_tokens':16}
    a,_=generate(m,ids,cfg,tok.eos_token_id);torch.manual_seed(42)
    b=m.generate(ids,max_new_tokens=16,temperature=.85,top_k=50,top_p=.95,do_sample=True,eos_token_id=tok.eos_token_id)[:,ids.shape[1]:]
    assert torch.equal(a,b)
    dump('results/phase2/task08b_inference/correctness.json',dict(greedy_native_cache_nocache_equal=True,sampling_native_equal=True,bos=tok.bos_token_id,eos=tok.eos_token_id,pad=tok.pad_token_id,default_and_false_tokenization_equal=tok(render(tok,s,'C0')).input_ids==ids[0].tolist(),cpu_smoke_s=t))

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','final','v2','pretrain'],default='dev');a=p.parse_args();torch.set_num_threads(4)
    tok=tokenizer();data=[json.loads(l) for l in Path('dataset/eval_v1.jsonl').read_text().splitlines()];dev=[s for s in data if s['split']=='dev']
    m=load_model('weights/pretrain_768.pth' if a.stage=='pretrain' else 'weights/full_sft_t4_seq512_768.pth')
    if a.stage=='dev':
        smoke(m,tok,dev)
        for name,change in CONFIGS.items():
            for seed in ([17,42,808] if name=='B5' else [42]):run(m,tok,dev,'dev_'+name+('_'+str(seed) if name=='B5' else ''),{**BASE,**change,'seed':seed})
    elif a.stage=='final':
        freeze=json.loads(Path('experiments/task08/selection.json').read_text())
        for name,cfg in freeze['final_configs'].items():run(m,tok,[s for s in data if s['split']=='test'],'test_'+name,cfg)
    elif a.stage=='v2':
        v2=[json.loads(l) for l in Path('dataset/eval_v2.jsonl').read_text().splitlines()];v2=[s for s in v2 if s['split']=='dev' and s['rule']!='open']
        freeze=json.loads(Path('experiments/task08/selection.json').read_text())
        for name in ['baseline','combined']:run(m,tok,v2,'v2dev_'+name,freeze['final_configs'][name],dataset='dataset/eval_v2.jsonl')
    else:
        pilot=[next(s for s in dev if s['task_type']==cat) for cat in sorted(set(s['task_type'] for s in dev))]
        for template in ['C4','Pbos','Ptext']:run(m,tok,pilot,'pretrain_'+template,{**BASE,'template':template},kind='pretrain')
        texts=['春天来了，树上的叶子','在数学中，三角形是','从前，有一只小猫','北京是中国的','水在零摄氏度时','太阳从东方']
        cont=[dict(s,id='continuation-'+str(i),input=texts[i],expected_output='',rule='open') for i,s in enumerate(pilot)]
        run(m,tok,cont,'pretrain_natural',{**BASE,'template':'Ptext'},kind='pretrain')
if __name__=='__main__':main()
