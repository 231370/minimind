import json
from pathlib import Path
import pytest
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from experiments.common import greedy, ROOT
from benchmarks.kv_cache import check_logits
from experiments.build_dataset import build
from experiments.evaluate import read_dataset, resume_rows, prompt_text
from experiments.scoring import score, aggregate, strict_json_equal, normalize

def sample(**kw):
    return {'input':'请只回答中国的首都是什么，不要解释。','expected_output':'北京','rule':'exact','echo_exempt':False,**kw}

@pytest.mark.parametrize('text,correct',[('北京',1),(' 北京。 ',1),('中国首都是北京',0),('北京和上海',0),('',0)])
def test_exact(text,correct): assert score(sample(),text)['score']==correct

@pytest.mark.parametrize('text,valid,correct',[('{"n":1}',True,1),('{"n":true}',True,0),('{"n":1,"x":2}',True,0),('```json\n{"n":1}\n```',False,0),('{"n":"1"}',True,0)])
def test_json(text,valid,correct):
    r=score(sample(rule='json',expected_output={'n':1}),text); assert r['format_compliant']==valid and r['score']==correct

def test_echo_new_output_only():
    s=sample(); assert not score(s,'北京')['prompt_echo']; assert score(s,s['input'])['prompt_echo']; assert not score({**s,'echo_exempt':True},s['input'])['prompt_echo']

def test_repetition():
    assert score(sample(),'中国首都是北京。'*10)['repetition']; assert not score(sample(),'北京')['repetition']

def test_abnormal():
    assert score(sample(),'')['abnormal']; assert score(sample(),'<think>没有闭合')['abnormal']; assert score(sample(),'北京',error='OOM')['score']==0

def test_dataset():
    dm=json.loads((ROOT/'experiments/dataset_manifest.json').read_text()); rows=read_dataset(ROOT/'dataset/eval_v1.jsonl',dm)
    assert rows==build(); assert len(rows)==200; assert sum(s['split']=='test' for s in rows)==140
    assert len(dm['protocol_b_test_ids'])==18

def test_dataset_tamper(tmp_path):
    p=tmp_path/'data'; p.write_text('bad')
    with pytest.raises(ValueError): read_dataset(p,{'sha256':'wrong'})

def test_resume(tmp_path):
    p=tmp_path/'samples'; m=tmp_path/'manifest'; m.write_text(json.dumps({'identity':{'a':1}})); p.write_text('{"sample_id":"1"}\n')
    assert len(resume_rows(p,m,{'a':1}))==1
    with pytest.raises(ValueError):resume_rows(p,m,{'a':2})

def test_aggregate():
    rows=[dict(task_type='instruction',generated_tokens=3,**score(sample(),'北京')),dict(task_type='instruction',generated_tokens=1,**score(sample(),''))]
    a=aggregate(rows); assert a['instruction_following']['numerator']==1; assert a['instruction_following']['denominator']==2; assert a['average_generated_tokens']==2

def test_small_model_cache_and_generation():
    torch.manual_seed(42)
    m=MiniMindForCausalLM(MiniMindConfig(hidden_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,intermediate_size=128,vocab_size=64,max_position_embeddings=64)).eval()
    ids=torch.tensor([[3,4,5,6]])
    check_logits(m,ids)
    a,_,cache=greedy(m,ids,8,True); b,_,_=greedy(m,ids,8,False)
    assert torch.equal(a,b); assert cache[0][0].shape==(1,11,2,16)
    reference=m.generate(ids,max_new_tokens=8,do_sample=False,temperature=1,top_k=0,top_p=1,eos_token_id=None)
    assert torch.equal(a,reference[:,ids.shape[1]:])

def test_protocol_b_identical_and_a_distinct():
    from experiments.common import tokenizer
    tok=tokenizer(); s=sample()
    assert prompt_text(tok,s,'pretrain','B')==prompt_text(tok,s,'sft','B')
    assert prompt_text(tok,s,'pretrain','A')!=prompt_text(tok,s,'sft','A')

def test_resume_cli_appends_missing_only(tmp_path,monkeypatch):
    import sys
    import experiments.evaluate as ev
    weight=tmp_path/'weight'; weight.write_bytes(b'fake')
    dest=tmp_path/'out'; calls=[]
    monkeypatch.setattr(ev,'load_model',lambda *args,**kw:object())
    def fake_generate(model,ids,steps,cache,eos):
        calls.append(1); return torch.tensor([[eos]]),{'total_s':.1},None
    monkeypatch.setattr(ev,'greedy',fake_generate)
    monkeypatch.setattr(sys,'argv',['evaluate','--weight',str(weight),'--kind','sft','--split','dev','--pilot','--output',str(dest)])
    ev.main(); assert len(calls)==6
    rows=(dest/'samples.jsonl').read_text().splitlines(); (dest/'samples.jsonl').write_text('\n'.join(rows[:3])+'\n')
    ev.main(); assert len(calls)==9
    assert len((dest/'samples.jsonl').read_text().splitlines())==6
    ev.main(); assert len(calls)==9
