"""Reproducible per-record mismatch and preprocessing summary; raw corpus stays ignored."""
import json,random,hashlib
from pathlib import Path
from collections import Counter
from experiments.common import tokenizer,dump
from experiments.task08.audit import dataset,examine
from dataset.lm_dataset import pre_processing_chat,post_processing_chat

def main():
 root=Path('results/phase2/task08c_data_audit');rows=[json.loads(l) for l in Path('.cache/task08/sft_sample.jsonl').read_text().splitlines()];tok=tokenizer();ds=dataset(tok,512);bad=[];counts=Counter();systems=Counter();reason_tokens=[]
 for i,row in enumerate(rows):
  msgs=row['conversations'];counts['single_turn' if sum(m['role']=='assistant' for m in msgs)==1 else 'multi_turn']+=1
  reason_tokens.append(sum(len(tok(m.get('reasoning_content') or '').input_ids) for m in msgs if m['role']=='assistant'))
  random.seed(808+i);processed=pre_processing_chat(msgs);systems.update(m['content'] for m in processed if m['role']=='system')
 for length in [256,512,768]:
  rr=[json.loads(x) for x in (root/f'supervision_{length}.jsonl').read_text().splitlines()];counts[f'mismatch_samples_{length}']=sum(x['mask_mismatch']>0 for x in rr);counts[f'user_supervised_samples_{length}']=sum(x['user_system_supervised']>0 for x in rr)
  if length==512:
   for st in [x for x in rr if x['mask_mismatch']>0]:
    i=st['index'];random.seed(808+i);msgs=pre_processing_chat(rows[i]['conversations']);p=post_processing_chat(ds.create_chat_prompt(msgs));_,ids,labels,roles,ref=examine(tok,ds,p,msgs)
    bad.append(dict(index=i,record_sha256=hashlib.sha256(json.dumps(rows[i],ensure_ascii=False,sort_keys=True).encode()).hexdigest(),leading_whitespace_assistant=any((m.get('content') or '').startswith(' ') for m in msgs if m['role']=='assistant'),stats=st,differences=[dict(position=j,id=ids[j],role=roles[j],label=labels[j],reference=ref[j]) for j in range(1,len(ids)) if labels[j]!=ref[j]]))
 dump(root/'supplement.json',dict(counts=counts,augmented_system_distribution=systems,reasoning_tokens_mean=sum(reason_tokens)/len(reason_tokens),reasoning_nonempty_samples=sum(x>0 for x in reason_tokens),mismatches_512=bad))
if __name__=='__main__':main()
