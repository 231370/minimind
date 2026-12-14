"""Isolated candidate: mask padding by position; guard all-ignore mean CE.
Does not fix marker injection; reject/escape untrusted literal role delimiters upstream.
Not imported by the training path.
"""
import torch
import torch.nn.functional as F

def candidate_labels(ds,ids,valid_length):
    labels=ds.generate_labels(ids)
    # BPE may merge the assistant header newline with leading content spaces.
    prefix=ds.bos_id[:-1]
    for pos in range(valid_length-len(prefix)):
        start=pos+len(prefix)
        if ids[pos:start]==prefix and ids[start:start+1]!=ds.bos_id[-1:] and ds.tokenizer.decode(ids[start:start+1]).startswith('\n'):
            end=start+1
            while end<valid_length and ids[end:end+len(ds.eos_id)]!=ds.eos_id:end+=1
            for j in range(start+1,min(end+len(ds.eos_id),valid_length)):labels[j]=ids[j]
    for i in range(valid_length,len(labels)):labels[i]=-100
    return labels

def safe_shifted_loss(logits,labels):
    y=labels[...,1:];x=logits[...,:-1,:]
    if not (y!=-100).any():return None
    return F.cross_entropy(x.reshape(-1,x.size(-1)),y.reshape(-1),ignore_index=-100)

@torch.inference_mode()
def verify():
    from experiments.common import tokenizer,load_model,dump,sha256
    from experiments.task08.audit import dataset,examine
    torch.set_num_threads(4);tok=tokenizer();m=load_model('weights/full_sft_t4_seq512_768.pth');messages=[dict(role='user',content='你好'),dict(role='assistant',content='你好。')];ds=dataset(tok,64);prompt=ds.create_chat_prompt(messages);rows=[]
    space=ds.create_chat_prompt([dict(role='user',content='问'),dict(role='assistant',content=' \n回答')]).replace('<think>\n\n</think>\n\n','')
    for name,p in [('normal',prompt),('missing_eos',prompt.rsplit(tok.eos_token,1)[0]),('leading_whitespace',space)]:
        stat,ids,labels,_,_=examine(tok,ds,p,messages);new=candidate_labels(ds,ids,len(tok(p).input_ids));x=torch.tensor([ids]);old=torch.tensor([labels]);fixed=torch.tensor([new]);out=m(x,labels=old)
        a=safe_shifted_loss(out.logits,old);b=safe_shifted_loss(out.logits,fixed)
        rows.append(dict(case=name,changed=sum(a!=b for a,b in zip(labels,new)),old_loss=float(out.loss) if torch.isfinite(out.loss) else None,old_loss_nonfinite=not bool(torch.isfinite(out.loss)),manual_old_loss=float(a) if a is not None else None,candidate_loss=float(b),finite=bool(torch.isfinite(b)),same_normal_labels=labels==new))
        assert torch.isnan(out.loss) if a is None else torch.allclose(a,out.loss)
    empty=torch.full((1,64),-100);out=m(torch.tensor([ids]),labels=empty)
    rows.append(dict(case='all_ignore',native_loss_nan=bool(torch.isnan(out.loss)),candidate_returns_none=safe_shifted_loss(out.logits,empty) is None))
    dump('results/phase2/task08c_data_audit/candidate_verification.json',dict(rows=rows,source_sha256=sha256(__file__),parameters_updated=False))
if __name__=='__main__':verify()
