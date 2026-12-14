"""Teacher forcing, suffix tokenization with explicit concatenation boundary check."""
import json,time
from pathlib import Path
import torch
from experiments.common import tokenizer,load_model,dump,metadata,sha256
from experiments.task08.inference import render,BASE,generate

@torch.inference_mode()
def teacher(m,tok,s,template):
    prompt=render(tok,s,template);answer=json.dumps(s['expected_output'],ensure_ascii=False,separators=(',',':')) if s['rule']=='json' else s['expected_output']
    prefix=tok(prompt,add_special_tokens=False).input_ids;suffix=tok(answer,add_special_tokens=False).input_ids
    combined=tok(prompt+answer,add_special_tokens=False).input_ids
    if combined!=prefix+suffix: return dict(sample_id=s['id'],template=template,error='tokenization boundary merge; skipped rather than shifted incorrectly',prefix_ids=prefix,suffix_ids=suffix,combined_ids=combined)
    ids=torch.tensor([prefix+suffix]);logits=m(ids).logits[0].float();per=[]
    for j,target in enumerate(suffix):
        pos=len(prefix)+j-1;logp=logits[pos].log_softmax(-1);rank=int((logits[pos]>logits[pos,target]).sum())+1
        per.append(dict(answer_position=j,logit_position=pos,target_id=target,prob=float(logp[target].exp()),nll=float(-logp[target]),rank=rank,top5=rank<=5,top50=rank<=50))
    eoslog=logits[-1];eosprob=eoslog.softmax(-1)[tok.eos_token_id];rank=int((eoslog>eoslog[tok.eos_token_id]).sum())+1
    return dict(sample_id=s['id'],template=template,prompt_ids=prefix,answer_ids=suffix,answer=answer,tokens=per,first_probability=per[0]['prob'],first_rank=per[0]['rank'],mean_nll=sum(p['nll'] for p in per)/len(per),top5_rate=sum(p['top5'] for p in per)/len(per),top50_rate=sum(p['top50'] for p in per)/len(per),eos_probability=float(eosprob),eos_rank=rank)

@torch.inference_mode()
def main():
    begin=time.perf_counter();torch.set_num_threads(4);tok=tokenizer();m=load_model('weights/full_sft_t4_seq512_768.pth');data=[json.loads(l) for l in Path('dataset/eval_v1.jsonl').read_text().splitlines()];dev=[s for s in data if s['split']=='dev']
    selected=[s for cat in ['knowledge','logic','reading','format','instruction'] for s in [r for r in dev if r['task_type']==cat][:3]]
    rows=[teacher(m,tok,s,t) for t in ['C0','C1','C2','C3','C4'] for s in selected]
    repeats=[]
    raw=[json.loads(l) for l in Path('results/phase2/task08b_inference/dev_B0/samples.jsonl').read_text().splitlines()]
    for r in [r for r in raw if r['repetition']][:6]:
        full=r['input_ids']+r['generated_ids'];logits=m(torch.tensor([full])).logits[0]
        per=[]
        for j,target in enumerate(r['generated_ids']):
            l=logits[len(r['input_ids'])+j-1];per.append(dict(position=j,id=target,text=tok.decode([target]),prob=float(l.softmax(-1)[target]),rank=int((l>l[target]).sum())+1))
        repeats.append(dict(sample_id=r['sample_id'],tokens=per))
    dump('results/phase2/task08b_inference/teacher_forcing.json',dict(rows=rows,repetition_trajectories=repeats,elapsed_s=time.perf_counter()-begin,environment=metadata(),weight_sha256=sha256('weights/full_sft_t4_seq512_768.pth'),source_sha256=sha256(__file__),warning='Teacher forced probabilities are NOT free generation accuracy; canonical forms fixed by dataset, no best-of-answer selection. EOS measured immediately after canonical answer, not after newline.'))
if __name__=='__main__':main()
