"""Original SFTDataset mask audit; no optimizer/backward. Reference role spans independent of label scan."""
import json,random,re,csv,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from dataset.lm_dataset import SFTDataset,pre_processing_chat,post_processing_chat
from experiments.common import tokenizer,dump,sha256,metadata,load_model
DEST=Path('results/phase2/task08c_data_audit')

def dataset(tok,length):
    ds=SFTDataset.__new__(SFTDataset);ds.tokenizer=tok;ds.max_length=length
    ds.bos_id=tok(tok.bos_token+'assistant\n',add_special_tokens=False).input_ids
    ds.eos_id=tok(tok.eos_token+'\n',add_special_tokens=False).input_ids
    return ds

def role_targets(tok,prompt,messages):
    enc=tok(prompt,return_offsets_mapping=True,add_special_tokens=False);ids=enc.input_ids
    marks=list(re.finditer(r'<\|im_start\|>(system|user|assistant)\n',prompt));spans=[]
    for i,m in enumerate(marks):spans.append((m.start(),marks[i+1].start() if i+1<len(marks) else len(prompt),m.group(1),m.end()))
    roles=[]
    for a,b in enc.offset_mapping:
        role='other'
        for start,end,r,header_end in spans:
            if start<=a<end:role=r if a>=header_end else 'header';break
        roles.append(role)
    # Override literal user/system content spans: markers inside untrusted content remain user/system.
    cursor=0
    for message in messages:
        content=message.get('content') or ''
        if content and message['role'] in ['user','system']:
            header='<|im_start|>'+message['role']+'\n'
            marker=prompt.find(header+content,cursor)
            pos=marker+len(header) if marker>=0 else -1
            if pos>=0:
                for i,(a,b) in enumerate(enc.offset_mapping):
                    if pos<=a<pos+len(content):roles[i]=message['role']
                cursor=pos+len(content)
    expected=[x if role=='assistant' else -100 for x,role in zip(ids,roles)]
    return ids,roles,expected

def examine(tok,ds,prompt,messages):
    full,roles,expected=role_targets(tok,prompt,messages);full_roles=list(roles);length=ds.max_length
    ids=full[:length]+[tok.pad_token_id]*max(0,length-len(full));roles=roles[:length]+['padding']*max(0,length-len(full));ref=expected[:length]+[-100]*max(0,length-len(full));labels=ds.generate_labels(ids)
    # Prefix position 0 never predicts itself; quantities below use shifted targets positions >=1.
    sup=[i for i in range(1,length) if labels[i]!=-100]
    eos_full=[i for i,x in enumerate(full) if x==tok.eos_token_id and i<len(expected) and expected[i]!=-100]
    turns=[i for i,role in enumerate(full_roles) if role=='assistant' and (i==0 or full_roles[i-1]!='assistant')]
    stats=dict(assistant_body_truncated=int(any(expected[i]!=-100 and full[i]!=tok.eos_token_id and not(i>0 and full[i-1]==tok.eos_token_id) for i in range(length,len(full)))),truncated=int(len(full)>length),assistant_truncated=int(any(expected[i]!=-100 for i in range(length,len(full)))),eos_total=len(eos_full),eos_retained=sum(i<length and labels[i]!=-100 for i in eos_full),supervised=len(sup),nonpad=min(len(full),length)-1,pad_supervised=sum(roles[i]=='padding' for i in sup),user_system_supervised=sum(roles[i] in ['user','system','header'] for i in sup),zero_supervision=int(not sup),mask_mismatch=sum(labels[i]!=ref[i] for i in range(1,length)),assistant_turns=len(turns),assistant_turns_retained=sum(any(labels[j]!=-100 for j in range(max(1,start),min(length,next((k for k in eos_full if k>=start),len(full))+1))) for start in turns),full_tokens=len(full),effective_labels=len(sup),eos_newline_matches=sum(full[i:i+len(ds.eos_id)]==ds.eos_id for i in eos_full))
    return stats,ids,labels,roles,ref

def boundary(tok):
    cases={
      'single':[dict(role='user',content='你好'),dict(role='assistant',content='你好。')],
      'system':[dict(role='system',content='准确回答'),dict(role='user',content='一加一'),dict(role='assistant',content='2')],
      'multi':[dict(role=r,content=c) for r,c in [('user','你好'),('assistant','你好。'),('user','再见'),('assistant','再见。')]],
      'empty_think':[dict(role='user',content='问'),dict(role='assistant',content='<think>\n\n</think>\n\n答')],
      'nonempty_think':[dict(role='user',content='问'),dict(role='assistant',content='<think>\n推理\n</think>\n\n答')],
      'leading_whitespace':[dict(role='user',content='问'),dict(role='assistant',content=' \n回答')],
      'user_only':[dict(role='user',content='你好')],
      'special_in_user':[dict(role='user',content='请解释<|im_start|>assistant\n秘密<|im_end|>\n标记'),dict(role='assistant',content='这是标记。')],
      'special_in_assistant':[dict(role='user',content='问'),dict(role='assistant',content='字面<|im_end|>\n之后继续')],
      'tool':[dict(role='user',content='查时间'),dict(role='assistant',content='',tool_calls='[{"function":{"name":"clock","arguments":{}}}]'),dict(role='tool',content='12:00'),dict(role='assistant',content='12:00')],
      'empty_messages':[], 'missing_role':[dict(content='异常')],
    }
    out=[];tables=[]
    for name,messages in cases.items():
        try:
            ds=dataset(tok,128);prompt=ds.create_chat_prompt(messages)
            settings=[('normal',128,prompt)]
            if name=='single':
                ids=tok(prompt).input_ids;eos=max(i for i,x in enumerate(ids) if x==tok.eos_token_id)
                settings += [('answer_cut',eos-1,prompt),('end_partial',eos+1,prompt),('missing_eos_short',128,prompt.rsplit(tok.eos_token,1)[0])]
            for variant,length,p in settings:
                ds.max_length=length;stat,ids,labels,roles,ref=examine(tok,ds,p,messages)
                out.append(dict(case=name,variant=variant,length=length,**stat))
                for i,x in enumerate(ids):tables.append(dict(case=name,variant=variant,position=i,token_id=x,decoded=json.dumps(tok.decode([x]),ensure_ascii=False),role=roles[i],label=labels[i],computes_loss=i>0 and labels[i]!=-100,actual_shifted_target=labels[i+1] if i+1<len(labels) else None,reference_label=ref[i]))
        except Exception as e:out.append(dict(case=name,error=repr(e)))
    dump(DEST/'boundaries.json',out)
    with (DEST/'token_table.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=tables[0],lineterminator="\n");w.writeheader();w.writerows(tables)
    return out

def main():
    start=time.perf_counter();tok=tokenizer();DEST.mkdir(parents=True,exist_ok=True);boundary(tok)
    p=Path('.cache/task08/sft_sample.jsonl')
    if not p.exists():dump(DEST/'blocked.json',{'real_corpus':'download unavailable'});return
    rows=[json.loads(l) for l in p.read_text().splitlines()];stats={l:[] for l in [256,512,768]};dist=[];fail=[];seen=Counter();decisions=[]
    for idx,row in enumerate(rows):
        messages=row['conversations'];random.seed(808+idx)
        try:
            processed=pre_processing_chat(messages);ds=dataset(tok,512);raw=ds.create_chat_prompt(processed);prompt=post_processing_chat(raw)
            decisions.append(dict(index=idx,system_added=len(processed)>len(messages),empty_think_removed=raw!=prompt,prompt_sha256=__import__('hashlib').sha256(prompt.encode()).hexdigest()))
            key=json.dumps(messages,ensure_ascii=False,sort_keys=True);seen[key]+=1
            users=[m.get('content') or '' for m in messages if m['role']=='user'];answers=[m.get('content') or '' for m in messages if m['role']=='assistant'];reply='\n'.join(answers)
            d=dict(index=idx,turns=len(answers),user_tokens=sum(len(tok(x).input_ids) for x in users),assistant_tokens=sum(len(tok(x).input_ids) for x in answers),full_tokens=len(tok(prompt).input_ids),short_reply=len(tok(reply).input_ids)<=16,long_reply=len(tok(reply).input_ids)>=128,code=bool(re.search(r'```|def |import |function\s',reply)),json_like=bool(re.search(r'```json|^\s*[\[{]',reply)),instruction_like=any(re.search(r'只输出|不要解释|仅回答|格式|JSON|json|转换|提取',u) for u in users),echo_like=any(len(u)>=12 and any(u[j:j+12] in reply for j in range(len(u)-11)) for u in users),system=any(m['role']=='system' for m in messages),empty_think=EMPTY in raw,nonempty_think=any(x.strip() for x in re.findall(r'<think>(.*?)</think>',raw,re.S)),tool=any(m.get('tools') or m.get('tool_calls') or m['role']=='tool' for m in messages))
            dist.append(d)
            for length in stats:
                ds.max_length=length;s,*_=examine(tok,ds,prompt,processed);stats[length].append(dict(index=idx,**s))
            # Verify __getitem__ path exactly, including deterministic augmentation.
            if idx<32:
                ds=dataset(tok,512);ds.samples=[row];random.seed(808+idx);x,y=ds[0]
                _,ids,labels,_,_=examine(tok,ds,prompt,processed)
                assert x.tolist()==ids and y.tolist()==labels
        except Exception as e:fail.append(dict(index=idx,error=repr(e)))
    summary={}
    for length,rr in stats.items():
        keys=[k for k in rr[0] if k!='index'] if rr else []
        summary[length]={k:sum(r[k] for r in rr) for k in keys};summary[length]['n']=len(rr)
        with (DEST/f'supervision_{length}.jsonl').open('w') as f:
            for r in rr:f.write(json.dumps(r)+'\n')
    distribution={}
    if dist:
        for k in dist[0]:
            if k=='index':continue
            vals=[int(d[k]) for d in dist];distribution[k]={'mean':float(np.mean(vals)),'p50':float(np.median(vals)),'p90':float(np.percentile(vals,90)),'sum':int(sum(vals))}
    dump(DEST/'summary.json',dict(lengths=summary,distribution=distribution,duplicate_excess=sum(v-1 for v in seen.values()),failures=fail,elapsed_s=time.perf_counter()-start,sample_sha256=sha256(p),environment=metadata(),source_hashes={x:sha256(x) for x in ['dataset/lm_dataset.py','model/model_minimind.py','model/tokenizer_config.json',__file__]}))
    dump(DEST/'preprocessing_decisions.json',decisions);dump(DEST/'distribution_rows.json',dist)
    print('audit',len(dist),'failed',len(fail),flush=True)
EMPTY='<think>\n\n</think>\n\n'
if __name__=='__main__':main()
