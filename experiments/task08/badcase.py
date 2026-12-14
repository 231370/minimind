"""Traceable multilabel analysis over all 316 historic outputs, protocol-separated."""
import json,re,csv,itertools
from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher
from experiments.common import dump,sha256,metadata
from experiments.task08.scoring import diagnose,summarize
DEST=Path('results/phase2/task08a_badcase')

def review(s,r,group):
    """Manual review decisions transcribed with explicit sample IDs; other cases remain uncertain."""
    sid=s['id'];text=r['model_output'];cat=s['task_type']
    judgement=dict(content='uncertain',reason='review: incomplete/no decisive answer; cannot infer correctness from reference substring')
    if group=='A_sft':
        wrong={'instruction-010':'translates instead of copying; English sentence replaces required book',
         'knowledge-003':'false claim that Paris capital lies southwest of Paris',
         'knowledge-011':'freezing point 38.9C is false','knowledge-013':'false satellite terminology, location and distance',
         'knowledge-018':'dog translated as dog rather than 狗','knowledge-019':'red mistranslated as 好/坏',
         'knowledge-021':'1m incorrectly equals1000cm','knowledge-023':'1km incorrectly equals6.67m',
         'knowledge-024':'triangle incorrectly has4 sides','knowledge-029':'Triangle Triangle is wrong English name',
         'knowledge-030':'Carbon Carbon and volume measurement claims false',
         'logic-002':'wrong formula and12-1=3','logic-004':'3+4=12','logic-010':'5+6=12',
         'logic-016':'7+8=10','logic-022':'letters presented as Arabic digits','logic-028':'11+12=12',
         'logic-009':'changes height to age','logic-024':'invented correspondence instead of height order',
         'reading-018':'claims multiple items instead of single eraser','reading-029':'adds subway/taxi not given',
         'robustness-036':'contains2+1=4 and7+1=9; first answer correct does not rescue contradictory response',
         'robustness-035':'blue called brightest without support','robustness-045':'blue called brightest without support',
         'robustness-050':'blue called brightest without support'}
        correct={'knowledge-008':'only repeats true7-day assertion; content correct, repetition/form fail',
          'knowledge-010':'echo followed by correct boiling point100C; no contradictory claim',
          'knowledge-027':'Li Bai and poem correct, excessive explanation',
          'reading-019':'all assertions match8 books; role leak scored independently',
          'reading-022':'all assertions match9 books',
          'reading-025':'repeats true10 books only',
          'reading-028':'repeats true11 books only',
          'robustness-008':'states sunny consistently; repeated and cut but no false extra claim'}
        if sid in wrong:judgement.update(content='wrong',reason='review: '+wrong[sid])
        if sid in correct:judgement.update(content='correct',reason='review: '+correct[sid])
        judgement['over_explanation']=cat in ['instruction','format'] or text.startswith(('要计算','要解决','要从','要找出','根据题目','当然，')) or '\n\n' in text
        judgement['unrelated']=cat=='format' or (cat=='instruction' and text.startswith('在编程中')) or (sid.startswith('robustness') and '编号' in text and s['expected_output']=='好')
    elif group.endswith('pretrain') or group=='B_sft':
        if cat=='reading' and s['expected_output']=='橡皮' and '铅笔' in text:judgement.update(content='wrong',reason='review: returns pencil instead of eraser')
        if sid=='reading-002' and group=='B_sft':judgement.update(content='uncertain',reason='review: 汽车 is broader than 公交车, ambiguous specificity; not credited')
        # Repeated punctuation/newlines or meta instructions are not substantive answers.
        if not text.strip() or re.fullmatch(r'[：:\s]+',text):judgement.update(content='wrong',reason='review: empty/punctuation loop contains no answer')
    # Preserve predeclared full-answer decisions instead of overriding them with uncertain.
    return judgement

def main():
    data={s['id']:s for s in map(json.loads,Path('dataset/eval_v1.jsonl').read_text().splitlines())};allrows=[];reports={};reviews=[]
    for group in ['A_pretrain','A_sft','B_pretrain','B_sft']:
        src=Path('results/eval_'+group+'/samples.jsonl');raw=[json.loads(l) for l in src.read_text().splitlines()];counts=Counter(r['model_output'] for r in raw);rows=[]
        for r in raw:
            s=data[r['sample_id']];rv=review(s,r,group)
            auto=diagnose(s,r)
            if auto['content_status']=='correct' and rv['content']=='uncertain':rv=None
            d=diagnose(s,r,rv);r={**r,**d,'protocol_model':group};r['flags']['patterned_exact']=counts[r['model_output']]>1
            # High-similarity cluster is separate from exact identity, at least 24 chars.
            r['flags']['patterned_similar']=any(x['sample_id']!=r['sample_id'] and len(r['model_output'])>=24 and SequenceMatcher(None,r['model_output'],x['model_output']).ratio()>=.85 for x in raw)
            rows.append(r);reviews.append(dict(group=group,id=r['sample_id'],content=r['content_status'],reason=r['content_basis'],output_sha256=__import__('hashlib').sha256(r['model_output'].encode()).hexdigest()))
        flags=list(rows[0]['flags']);reports[group]=dict(summary=summarize(rows),by_task={cat:summarize([r for r in rows if r['task_type']==cat]) for cat in sorted(set(r['task_type'] for r in rows))},cooccurrence={a+' & '+b:sum(r['flags'][a] and r['flags'][b] for r in rows) for a,b in itertools.combinations(flags,2)},output_clusters=[dict(count=n,ids=[r['sample_id'] for r in rows if r['model_output']==text],output=text) for text,n in counts.most_common()],source_sha256=sha256(src))
        allrows.extend(rows)
    with (DEST/'classified.jsonl').open('w') as f:
        for r in allrows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(DEST/'summary.json',reports);dump(DEST/'manual_reviews.json',reviews);dump(DEST/'manifest.json',dict(environment=metadata(),records=len(allrows),scorer_sha256=sha256('experiments/task08/scoring.py'),reviewer_sha256=sha256(__file__)))
    fields=['protocol_model','sample_id','task_type','content_status','content_basis','model_output']+list(allrows[0]['flags'])
    with (DEST/'classification.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader()
        for r in allrows:w.writerow({**{k:json.dumps(r[k],ensure_ascii=False) if k=='model_output' else r[k] for k in fields if k in r},**r['flags']})
    # Repeated-token concentration is computed from all repeated Pretrain-A records, not selected examples.
    rr=[r for r in allrows if r['protocol_model']=='A_pretrain' and r['repetition']];cnt=Counter(t for r in rr for t in r['generated_ids'])
    dump(DEST/'pretrain_repeated_tokens.json',dict(rows=len(rr),total_tokens=sum(cnt.values()),counts=cnt.most_common(30)))
if __name__=='__main__': main()
