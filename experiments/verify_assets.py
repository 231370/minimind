"""Inventory original files, strict load and CPU/MPS smoke inference."""
import json
from pathlib import Path
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from experiments.common import ROOT, sha256, dump, metadata, load_model, tokenizer, greedy

def main():
    inventory=[]
    for p in sorted((ROOT/'minimind_assets').rglob('*')):
        if p.is_file() and p.name != '.DS_Store':
            inventory.append({'path':str(p.relative_to(ROOT)),'size_bytes':p.stat().st_size,'sha256':sha256(p)})
    dump(ROOT/'results/asset_manifest.json', inventory)
    tok=tokenizer(); text='你好，世界！'; ids=tok.encode(text,add_special_tokens=False)
    report={'environment':metadata(),'mps_built':torch.backends.mps.is_built(),'mps_available':torch.backends.mps.is_available(),
            'tokenizer_test':{'input':text,'ids':ids,'decoded':tok.decode(ids)},'models':{}}
    for name in ['pretrain_768','full_sft_t4_seq512_768']:
        path=ROOT/'minimind_assets/weights'/f'{name}.pth'
        s=torch.load(path,map_location='cpu',weights_only=True)
        report['models'][name]={'shapes':{k:list(v.shape) for k,v in s.items()},'dtypes':sorted(set(str(t.dtype) for t in s.values())), 'sha256':sha256(path)}
        for device in ['cpu']+(['mps'] if torch.backends.mps.is_available() else []):
            m=load_model(path,device)
            x=tok.apply_chat_template([{'role':'user','content':'中国的首都是哪里？'}],tokenize=True,add_generation_prompt=True,return_tensors='pt') if name.startswith('full') else tok('中国的首都是',return_tensors='pt',add_special_tokens=False).input_ids
            out,t,_=greedy(m,x.to(device),32,stop_eos=tok.eos_token_id)
            report['models'][name][device]={'output':tok.decode(out[0],skip_special_tokens=True),'timing':t,'parameters':sum(p.numel() for p in m.parameters())}
            del m
    for device in ['cpu']+(['mps'] if torch.backends.mps.is_available() else []):
        m=MiniMindForCausalLM(MiniMindConfig(hidden_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=16,intermediate_size=128,max_position_embeddings=64)).to(device).eval()
        with torch.inference_mode():
            y=m(torch.tensor([ids[:4]],device=device)).logits
        report['random_smoke_'+device]=list(y.shape)
    ck=torch.load(ROOT/'minimind_assets/checkpoints/full_sft_t4_seq512_768_resume.pth',map_location='cpu',weights_only=True)
    report['sft_checkpoint']={k:v for k,v in ck.items() if isinstance(v,(int,float,str,type(None)))}
    report['sft_checkpoint']['model_equal_weights']=all(torch.equal(v, s[k]) for k,v in ck['model'].items())
    dump(ROOT/'results/weight_verification.json',report)
    print(json.dumps({k:{d:v[d] for d in ['cpu','mps'] if d in v} for k,v in report['models'].items()},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
