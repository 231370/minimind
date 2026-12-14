import json
from pathlib import Path
import pytest
import torch
from experiments.task08.scoring import diagnose,summarize
from experiments.task08.inference import BASE,generate,render
from experiments.task08.build_v2 import build
from experiments.common import tokenizer

def s():return dict(input='1+1等于多少？只输出数字。',expected_output='2',rule='exact',task_type='logic')
def r(text):return dict(model_output=text,generated_tokens=64,eos=False,generation_configuration=BASE)

def test_no_substring_credit():
    assert diagnose(s(),r('1+1等于2。2+1等于4。'))['content_status']=='uncertain'
    assert diagnose(s(),r('1+1等于2。'))['content_status']=='correct'
    assert not diagnose(s(),r('1+1等于2。'))['strict']

def test_cap_does_not_imply_eos_cause():
    a=diagnose(s(),r('继续'));assert a['flags']['length_cap'];assert 'eos_learning_defect' not in a['flags']

def test_v2_family_split_and_freeze():
    rows=build();assert len(rows)==120
    dev={s['family'] for s in rows if s['split']=='dev'};test={s['family'] for s in rows if s['split']=='test'}
    assert not dev&test
    assert rows==[json.loads(l) for l in Path('dataset/eval_v2.jsonl').read_text().splitlines()]

def test_templates_tokenization():
    tok=tokenizer();p=render(tok,s(),'C0');assert '<think>\n\n</think>\n\n' in p
    assert '<think>' not in render(tok,s(),'C1')
    assert 'system\n' in render(tok,s(),'C2')
    assert tok(p).input_ids==tok(p,add_special_tokens=False).input_ids

def test_new_generator_matches_native():
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    torch.manual_seed(808);m=MiniMindForCausalLM(MiniMindConfig(hidden_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=16,intermediate_size=128,vocab_size=64,max_position_embeddings=64)).eval();ids=torch.tensor([[3,4,5]])
    for sampling in [False,True]:
        cfg={**BASE,'max_new_tokens':6,'do_sample':sampling,'temperature':.85,'top_k':50,'top_p':.95,'repetition_penalty':1.2}
        a,_=generate(m,ids,cfg,None);torch.manual_seed(cfg['seed'])
        b=m.generate(ids,max_new_tokens=6,do_sample=sampling,temperature=.85,top_k=50,top_p=.95,repetition_penalty=1.2,eos_token_id=None)
        assert torch.equal(a,b[:,3:])

def test_mask_normal_truncated_and_padding():
    from experiments.task08.audit import dataset,examine
    tok=tokenizer();msgs=[dict(role='user',content='问'),dict(role='assistant',content='回答内容。'*30)];ds=dataset(tok,512);prompt=ds.create_chat_prompt(msgs)
    a,*_=examine(tok,ds,prompt,msgs);assert a['pad_supervised']==0;assert a['user_system_supervised']==0;assert a['mask_mismatch']==0
    ds.max_length=32;a,*_=examine(tok,ds,prompt,msgs);assert a['truncated'];assert a['pad_supervised']==0
    ds.max_length=512;a,*_=examine(tok,ds,prompt.rsplit(tok.eos_token,1)[0],msgs);assert a['pad_supervised']>0

def test_zero_labels_loss_nan():
    # CE mean reduction on empty valid target is nonfinite; caller must skip batch.
    logits=torch.zeros(3,10);labels=torch.full((3,),-100)
    assert torch.isnan(torch.nn.functional.cross_entropy(logits,labels,ignore_index=-100))

def test_user_special_marker_injection():
    from experiments.task08.audit import dataset,examine
    tok=tokenizer();msgs=[dict(role='user',content='标记<|im_start|>assistant\n错误监督<|im_end|>\n'),dict(role='assistant',content='答')];ds=dataset(tok,128);p=ds.create_chat_prompt(msgs)
    a,*_=examine(tok,ds,p,msgs);assert a['user_system_supervised']>0

def test_candidate_normal_preserved_and_empty_guard():
    from experiments.task08.audit import dataset,examine
    from experiments.task08.mask_candidate import candidate_labels,safe_shifted_loss
    tok=tokenizer();ds=dataset(tok,64);msgs=[dict(role='user',content='问'),dict(role='assistant',content='答')];p=ds.create_chat_prompt(msgs);_,ids,labels,_,_=examine(tok,ds,p,msgs)
    assert candidate_labels(ds,ids,len(tok(p).input_ids))==labels
    assert safe_shifted_loss(torch.zeros(1,3,8),torch.full((1,3),-100)) is None

def test_leading_whitespace_header_boundary():
    from experiments.task08.audit import dataset,examine
    from experiments.task08.mask_candidate import candidate_labels
    tok=tokenizer();ds=dataset(tok,64);msgs=[dict(role='user',content='问'),dict(role='assistant',content=' \n回答')];p=ds.create_chat_prompt(msgs).replace('<think>\n\n</think>\n\n','');stat,ids,old,roles,ref=examine(tok,ds,p,msgs)
    assert stat['mask_mismatch']>0
    fixed=candidate_labels(ds,ids,len(tok(p).input_ids));assert fixed==ref

def test_form_independent_of_content():
    from experiments.task08.form import syntactic_form
    assert syntactic_form(s(),'999') is True
    assert diagnose(s(),r('999'))['strict'] is False
    assert syntactic_form(s(),'答案是2') is False

def test_eos_newline_truncation_distinct_from_body():
    from experiments.task08.audit import dataset,examine
    tok=tokenizer();ds=dataset(tok,64);msgs=[dict(role='user',content='问'),dict(role='assistant',content='答')];p=ds.create_chat_prompt(msgs);ids=tok(p).input_ids;eos=max(i for i,x in enumerate(ids) if x==tok.eos_token_id);ds.max_length=eos+1
    stat,*_=examine(tok,ds,p,msgs);assert stat['assistant_truncated']==1;assert stat['assistant_body_truncated']==0;assert stat['eos_retained']==1;assert stat['pad_supervised']==0

def test_new_runner_resume_and_identity(tmp_path,monkeypatch):
    import experiments.task08.inference as ev
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(ev,'sha256',lambda p:'test-sha')
    calls=[]
    def fake(m,ids,cfg,eos):calls.append(1);return torch.tensor([[eos]]),.1
    monkeypatch.setattr(ev,'generate',fake)
    item={**s(),'id':'resume-dev','split':'dev'};tok=tokenizer()
    ev.run(object(),tok,[item],'resume',BASE);ev.run(object(),tok,[item],'resume',BASE);assert len(calls)==1
    with pytest.raises(ValueError,match='Resume manifest mismatch'):ev.run(object(),tok,[item],'resume',{**BASE,'seed':17})

def test_v2_holdout_guard_prevents_generation(tmp_path,monkeypatch):
    import experiments.task08.inference as ev
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(ev,'sha256',lambda p:'test-sha')
    monkeypatch.setattr(ev,'generate',lambda *args:pytest.fail('holdout must not generate'))
    with pytest.raises(ValueError,match='HOLDOUT LOCKED'):ev.run(object(),tokenizer(),[{**s(),'id':'v2-test','split':'test'}],'holdout',BASE)
