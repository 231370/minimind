import json
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, repeat_kv
from experiments.common import ROOT, DEFAULT_CONFIG, dump, metadata

def main():
    torch.manual_seed(42); cfg=json.loads(DEFAULT_CONFIG.read_text()); rows=[]; caches=[]
    h=cfg['hidden_size']; d=cfg['head_dim']; q=cfg['num_attention_heads']; layers=cfg['num_hidden_layers']; f=cfg['intermediate_size']; v=cfg['vocab_size']
    for kind,kv in [('MHA',8),('GQA',4),('MQA',1)]:
        c=MiniMindConfig(**{**cfg,'num_key_value_heads':kv}); m=MiniMindForCausalLM(c).eval()
        projections={n:sum(p.numel() for p in getattr(m.model.layers[0].self_attn,n).parameters()) for n in ['q_proj','k_proj','v_proj','o_proj']}
        theory_proj={'q_proj':h*q*d,'k_proj':h*kv*d,'v_proj':h*kv*d,'o_proj':q*d*h}
        assert projections==theory_proj
        attention=sum(p.numel() for p in m.model.layers[0].self_attn.parameters())
        theory_attention=sum(theory_proj.values())+2*d
        theory_total=v*h+layers*(theory_attention+3*h*f+2*h)+h
        actual_total=sum(p.numel() for p in m.parameters())
        assert theory_total==actual_total and theory_attention==attention
        with torch.inference_mode(): out=m(torch.tensor([[3]*64]),use_cache=True,logits_to_keep=1)
        logical=sum(t.numel()*t.element_size() for pair in out.past_key_values for t in pair)
        storage=sum(t.untyped_storage().nbytes() for pair in out.past_key_values for t in pair)
        assert logical==2*64*kv*d*layers*4
        x=out.past_key_values[0][0]; expanded=repeat_kv(x,q//kv)
        rows.append({'kind':kind,'kv_heads':kv,'projections_per_layer':projections,'attention_per_layer':attention,'attention_all_layers':attention*layers,'whole_model':actual_total,'cache_shape':list(x.shape),'cache_logical_bytes_seq64_fp32':logical,'cache_storage_bytes_seq64_fp32':storage,'repeat_kv_shares_storage':x.untyped_storage().data_ptr()==expanded.untyped_storage().data_ptr(),'expanded_shape':list(expanded.shape)})
        for batch in [1,4]:
            for seq in [64,128,256,512,1024,2048]:
                for dtype,bytes_per in [('float32',4),('float16',2)]:
                    caches.append({'kind':kind,'batch':batch,'sequence':seq,'dtype':dtype,'bytes':2*batch*seq*kv*d*layers*bytes_per})
        del m,out
    dump(ROOT/'results/gqa/parameters.json',rows); dump(ROOT/'results/gqa/cache_theory.json',caches); dump(ROOT/'results/gqa/manifest.json',{'environment':metadata(),'config':cfg,'random_models_structure_only':True})
    fig,ax=plt.subplots()
    for kind in ['MHA','GQA','MQA']:
        rr=[r for r in caches if r['kind']==kind and r['batch']==1 and r['dtype']=='float32']; ax.plot([r['sequence'] for r in rr],[r['bytes']/2**20 for r in rr],label=kind,marker='o')
    ax.set(xlabel='Sequence length',ylabel='Logical KV cache (MiB), batch=1, FP32'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'results/gqa/cache.png')
    print(json.dumps(rows,indent=2))
if __name__=='__main__': main()
