"""Read-only final artifact checks. No generation; never evaluates holdout."""
import json,subprocess
from pathlib import Path
from experiments.common import sha256,dump,metadata

def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def main():
 root=Path('results/phase2');v1=rows(Path('dataset/eval_v1.jsonl'));v2=rows(Path('dataset/eval_v2.jsonl'));dm=json.loads(Path('experiments/task08/v2_manifest.json').read_text());assert sha256('dataset/eval_v2.jsonl')==dm['sha256'];assert len(v2)==120
 assert len(rows(root/'task08a_badcase/classified.jsonl'))==316
 done=[];total=0;seconds=0;tokens=0
 for p in (root/'task08b_inference').glob('*/samples.jsonl'):
  rr=rows(p);manifest=json.loads((p.parent/'manifest.json').read_text())['identity'];assert {r['sample_id'] for r in rr}==set(manifest['ids']);assert len(rr)==len(set(r['sample_id'] for r in rr));assert all(not r['error'] for r in rr)
  hold={s['id'] for s in v2 if s['split']=='test'};assert not hold.intersection(r['sample_id'] for r in rr)
  if p.parent.name.startswith('dev_'):assert len(rr)==60
  if p.parent.name.startswith('test_'):assert len(rr)==140
  done.append(p.parent.name);total+=len(rr);seconds+=sum(r['inference_time_s'] for r in rr);tokens+=sum(r['generated_tokens'] for r in rr)
 assert len(done)==25 # 14 dev +4 history +2 v2dev +4 pretrain +1 open
 regression=json.loads((root/'task08b_inference/baseline_regression.json').read_text());assert regression['identical_generated_tokens']==140
 c=json.loads((root/'task08c_data_audit/summary.json').read_text());assert not c['failures'];assert all(m['n']==10000 and m['pad_supervised']==0 and m['user_system_supervised']==0 for m in c['lengths'].values())
 candidate=json.loads((root/'task08c_data_audit/candidate_corpus.json').read_text());assert candidate['changed_samples']==5
 core=subprocess.check_output(['git','diff','f659b55','--','model','trainer','dataset/lm_dataset.py','eval_llm.py'],text=True);assert not core
 oldpaths=['dataset/eval_v1.jsonl','experiments/scoring.py','results/eval_A_pretrain','results/eval_A_sft','results/eval_B_pretrain','results/eval_B_sft'];assert not subprocess.check_output(['git','diff','2415562','--']+oldpaths,text=True)
 weights={'weights/pretrain_768.pth':'a900d8585a1ad9fc2c75454759368e10491978fe723d5dea1590e882be489029','weights/full_sft_t4_seq512_768.pth':'3d9cc6ffc8f871e3821d69fcf3d8f0d922be84b5bfcbfef62903a20da14e3a3f'}
 assert all(sha256(p)==h for p,h in weights.items())
 sources={str(p):sha256(p) for p in Path('experiments/task08').glob('*') if p.is_file()};sources['tests/test_task08.py']=sha256('tests/test_task08.py')
 dump(root/'validation.json',dict(passed=True,experiments=sorted(done),formal_generated_records=total,generated_tokens=tokens,inference_wall_s_sum=seconds,v2_holdout_results=0,historical_records_classified=316,real_corpus_sample=10000,training_executed=False,source_hashes=sources,weight_hashes=weights,environment=metadata()))
 print('validated',total,'generated records',tokens,'tokens',round(seconds,2),'inference seconds')
if __name__=='__main__':main()
