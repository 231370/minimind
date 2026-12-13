"""Frozen v1 rules; only newly generated text is scored."""
import json
import re
import unicodedata
from collections import Counter

def normalize(s):
    s=unicodedata.normalize('NFKC',str(s))
    return re.sub(r'\s+','',s).rstrip('。.!！')

def strict_json_equal(a,b):
    if type(a) is not type(b): return False
    if isinstance(a,dict): return a.keys()==b.keys() and all(strict_json_equal(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(strict_json_equal(x,y) for x,y in zip(a,b))
    return a==b

def score(sample, text, eos=False, error=None):
    plain=normalize(text); prompt=normalize(sample['input'])
    echo=False
    if not sample.get('echo_exempt',False) and len(prompt)>=12:
        echo=any(prompt[i:i+12] in plain for i in range(len(prompt)-11))
    grams=[plain[i:i+4] for i in range(max(0,len(plain)-3))]
    dup=(len(grams)-len(set(grams)))/len(grams) if grams else 0
    repeated=bool((len(plain)>=24 and dup>=.35) or re.search(r'(.{2,12}?)\1{3,}',plain))
    empty=not text.strip()
    malformed=('<think>' in text and '</think>' not in text) or any(s in text for s in ['<|im_start|>','<|im_end|>','�'])
    compliance=None; correct=False
    if sample['rule']=='json':
        try:
            value=json.loads(text.strip()); compliance=True; correct=strict_json_equal(value,sample['expected_output'])
        except (ValueError,TypeError): compliance=False
    else: correct=plain==normalize(sample['expected_output'])
    if error: correct=False; compliance=False if compliance is not None else None
    reasons=[name for name,flag in [('inference_error',bool(error)),('empty',empty),('prompt_echo',echo),('repetition',repeated),('malformed',malformed),('wrong_answer',not correct)] if flag]
    return {'score':int(correct),'format_compliant':compliance,'prompt_echo':echo,'repetition':repeated,'empty':empty,'abnormal':bool(error or empty or echo or repeated or malformed),'eos':eos,'failure_reason':reasons,'repeated_4gram_fraction':dup}

def wilson(k,n):
    if not n: return None
    z=1.96; mid=(k/n+z*z/(2*n))/(1+z*z/n); half=z*((k/n*(1-k/n)/n+z*z/(4*n*n))**.5)/(1+z*z/n)
    return [mid-half,mid+half]

def aggregate(rows):
    metrics={}
    def metric(name,rr,key):
        n=len(rr); k=sum(bool(r[key]) for r in rr)
        metrics[name]={'numerator':k,'denominator':n,'rate':k/n if n else None,'wilson_95':wilson(k,n)}
    for cat in sorted(set(r['task_type'] for r in rows)):
        metric(cat+'_accuracy', [r for r in rows if r['task_type']==cat],'score')
    metric('instruction_following',[r for r in rows if r['task_type']=='instruction'],'score')
    metric('format_compliance',[r for r in rows if r['task_type']=='format'],'format_compliant')
    for key in ['prompt_echo','repetition','empty','abnormal','eos']: metric(key,rows,key)
    metrics['average_generated_tokens']=sum(r['generated_tokens'] for r in rows)/len(rows) if rows else None
    return metrics
