"""Compare candidate labels on sampled corpus; no forward or updates."""
import json,random
from pathlib import Path
from experiments.common import tokenizer,dump,sha256
from experiments.task08.audit import dataset,examine
from experiments.task08.mask_candidate import candidate_labels
from dataset.lm_dataset import pre_processing_chat,post_processing_chat

def main():
 tok=tokenizer();ds=dataset(tok,512);p=Path('.cache/task08/sft_sample.jsonl');rows=[json.loads(l) for l in p.read_text().splitlines()];changes=[];total=0
 for i,row in enumerate(rows):
  random.seed(808+i);msgs=pre_processing_chat(row['conversations']);text=post_processing_chat(ds.create_chat_prompt(msgs));valid=min(512,len(tok(text).input_ids));ids=tok(text).input_ids[:512];ids += [tok.pad_token_id]*(512-len(ids));old=ds.generate_labels(ids);new=candidate_labels(ds,ids,valid);delta=sum(a!=b for a,b in zip(old,new));total+=sum(v!=-100 for v in new[1:])
  if delta:changes.append(dict(index=i,changed_labels=delta,old_supervised=sum(x!=-100 for x in old[1:]),new_supervised=sum(x!=-100 for x in new[1:])))
 dump('results/phase2/task08c_data_audit/candidate_corpus.json',dict(n=len(rows),length=512,changed_samples=len(changes),changes=changes,new_supervised=total,sample_sha256=sha256(p),candidate_sha256=sha256('experiments/task08/mask_candidate.py')))
if __name__=='__main__':main()
