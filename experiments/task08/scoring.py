"""Conservative diagnostic rules, independent of frozen v1. No substring credit."""
import json
import re
from collections import Counter
from experiments.scoring import score, normalize, strict_json_equal, wilson

def diagnose(s,r,review=None):
    text=r['model_output']; n=normalize(text)
    v1=score(s,text,r.get('eos',False),r.get('error'))
    content='correct' if v1['score'] else 'uncertain'
    reason='whole response equals reference' if v1['score'] else 'semantic review required; no substring credit'
    if review:
        content=review['content']; reason=review['reason']
    syntax=None; structure=None
    if s['rule']=='json':
        try:
            value=json.loads(text); syntax=True; structure=strict_json_equal(value,s['expected_output'])
            content='correct' if structure else 'wrong'; reason='complete JSON parsed and compared with type-sensitive reference'
        except (ValueError,TypeError): syntax=False
    # Only full, single factual assertions. No answer-in-long-text heuristic.
    e=str(s['expected_output'])
    allowed=[e,e+'。']
    if s['task_type']=='logic' or '1+1' in s['input']:
        m=re.search(r'(\d+[+\-]\d+)等于',s['input'])
        if m: allowed += [m[1]+'等于'+e+'。',m[1]+'='+e+'。']
    m=re.search(r'阅读：(\S+?)有(\d+)本书',s['input'])
    if m: allowed += [m[1]+'有'+e+'本书。']
    if s['expected_output']=='晴天': allowed += ['天气是晴天。','文中天气是晴天。','天气是晴天。\n因此，文中天气是晴天。','文中天气是晴天。\n因此，文中天气是晴天。']
    if not review and s['rule']=='exact' and text.strip() in allowed:
        content='correct'; reason='predeclared whole-response equivalent assertion'
    cap=r.get('generation_configuration',{}).get('max_new_tokens',64)
    flags={
      'correct_content_wrong_format':content=='correct' and not v1['score'],
      'content_wrong':content=='wrong','prompt_echo':v1['prompt_echo'],
      'mechanical_repetition':v1['repetition'],
      'unrelated': bool(review and review.get('unrelated')),
      'over_explanation': bool(review and review.get('over_explanation')),
      'json_syntax_error':syntax is False,'json_structure_content_error':syntax is True and not structure,
      'special_token_leak':bool(re.search(r'<\|[^>]+\|>|</?think>|</?tool_',text)),
      'empty':not text.strip(),'length_cap':r['generated_tokens']==cap and not r.get('eos'),
      'no_eos_observed':not r.get('eos',False),
      'unfinished': bool(text.strip() and not re.search(r'[。！？.!?}\]”"]$',text.strip()) and r['generated_tokens']==cap),
    }
    form=bool(syntax) if s['rule']=='json' else bool(v1['score'])
    return {**v1,'strict':bool(v1['score']),'content_status':content,'content_basis':reason,
            'output_form':form,'json_syntax':syntax,'json_correct':structure,'flags':flags}

def summarize(rows):
    n=len(rows); out={'n':n}
    for key in ['strict','output_form','prompt_echo','repetition','abnormal','eos']:
        k=sum(bool(r[key]) for r in rows); out[key]={'k':k,'n':n,'rate':k/n if n else None,'wilson95':wilson(k,n)}
    for status in ['correct','wrong','uncertain']:
        k=sum(r['content_status']==status for r in rows); out['content_'+status]={'k':k,'n':n,'rate':k/n if n else None}
    for key in ['json_syntax','json_correct']:
        rr=[r for r in rows if r[key] is not None]; k=sum(bool(r[key]) for r in rr)
        out[key]={'k':k,'n':len(rr),'rate':k/len(rr) if rr else None}
    instruction=[r for r in rows if r['task_type']=='instruction']
    out['instruction_following']={'k':sum(r['strict'] for r in instruction),'n':len(instruction)}
    counts=Counter(r['model_output'] for r in rows)
    out['unique_outputs']=len(counts)
    out['duplicate_excess_rate']=(n-len(counts))/n if n else None
    out['duplicate_member_rate']=sum(v for v in counts.values() if v>1)/n if n else None
    out['mean_tokens']=sum(r['generated_tokens'] for r in rows)/n if n else None
    out['total_inference_s']=sum(r['inference_time_s'] for r in rows)
    out['flags']={k:{'k':sum(r['flags'][k] for r in rows),'n':n} for k in rows[0]['flags']} if rows else {}
    return out
