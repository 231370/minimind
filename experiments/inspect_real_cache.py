"""Cross-check real SFT cache tensors against the structural formula."""
import torch
from experiments.common import ROOT, load_model, tokenizer, dump, sha256, metadata

def main():
    path=ROOT/'weights/full_sft_t4_seq512_768.pth'; m=load_model(path); tok=tokenizer(); ids=tok('天气很好。',add_special_tokens=False).input_ids
    rows=[]
    for seq in [64,512]:
        x=torch.tensor([(ids*((seq+len(ids)-1)//len(ids)))[:seq]])
        with torch.inference_mode():out=m(x,use_cache=True,logits_to_keep=1)
        tensors=[t for pair in out.past_key_values for t in pair]
        logical=sum(t.numel()*t.element_size() for t in tensors); storage=sum(t.untyped_storage().nbytes() for t in tensors)
        expected=2*seq*m.config.num_key_value_heads*m.config.head_dim*m.config.num_hidden_layers*4
        assert logical==storage==expected
        rows.append({'sequence':seq,'layer_shapes':[[list(t.shape) for t in pair] for pair in out.past_key_values],'dtype':str(tensors[0].dtype),'logical_bytes':logical,'storage_bytes':storage,'theory_bytes':expected})
    dump(ROOT/'results/gqa/real_sft_cache.json',{'weight_sha256':sha256(path),'environment':metadata(),'rows':rows,'note':'Tensor logical/storage bytes only; not allocator/device peak memory.'})
if __name__=='__main__':main()
