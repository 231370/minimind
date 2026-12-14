"""Reproducible supplementary probes. No training. Explicit mode selects outputs."""
import argparse,json,random
from pathlib import Path
import torch
from experiments.common import tokenizer,load_model,dump,greedy
from experiments.task08.inference import run,BASE,render

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['combination','open','constructor','device']);a=p.parse_args();torch.set_num_threads(4);tok=tokenizer();base=Path('results/phase2')
 if a.mode=='constructor':
  from dataset.lm_dataset import SFTDataset
  from experiments.task08.audit import dataset
  f=Path('.cache/task08/constructor32.jsonl');f.write_text('\n'.join(Path('.cache/task08/sft_sample.jsonl').read_text().splitlines()[:32])+'\n');ds=SFTDataset(str(f),tok,512);clone=dataset(tok,512);clone.samples=[json.loads(l) for l in f.read_text().splitlines()]
  for i in range(32):
   random.seed(808+i);x,y=ds[i];random.seed(808+i);xx,yy=clone[i];assert x.tolist()==xx.tolist() and y.tolist()==yy.tolist()
  dump(base/'task08c_data_audit/original_constructor.json',dict(real_dataset_constructor_items_verified=32,feature_schema_and_getitem_equal=True));return
 rows=[json.loads(l) for l in Path('dataset/eval_v2.jsonl' if a.mode=='open' else 'dataset/eval_v1.jsonl').read_text().splitlines()];dev=[s for s in rows if s['split']=='dev']
 if a.mode=='device':
  data=[];s=dev[0]
  for device in ['cpu','mps']:
   try:
    m=load_model('weights/full_sft_t4_seq512_768.pth',device);ids=tok(render(tok,s,'C0'),return_tensors='pt').input_ids.to(device);greedy(m,ids,8,True,None)
    for i in range(3):
     _,t,_=greedy(m,ids,64,True,tok.eos_token_id);data.append(dict(device=device,repeat=i,**t))
   except Exception as e:data.append(dict(device=device,error=repr(e)))
  dump(base/'task08b_inference/device_probe.json',data);return
 m=load_model('weights/full_sft_t4_seq512_768.pth')
 if a.mode=='combination':run(m,tok,dev,'dev_combined',{**BASE,'template':'C4','scope':'generated','repetition_penalty':1.2})
 else:run(m,tok,[s for s in dev if s['rule']=='open'],'v2open_manual',BASE,dataset='dataset/eval_v2.jsonl')
if __name__=='__main__':main()
