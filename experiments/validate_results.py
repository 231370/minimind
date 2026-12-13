"""Validate saved outputs without rerunning inference or changing results."""
import json
from pathlib import Path
from experiments.common import ROOT, sha256, dump
from experiments.scoring import score, aggregate

def main():
    samples={r['id']:r for r in (json.loads(l) for l in (ROOT/'dataset/eval_v1.jsonl').read_text().splitlines())}
    dm=json.loads((ROOT/'experiments/dataset_manifest.json').read_text()); assert sha256(ROOT/'dataset/eval_v1.jsonl')==dm['sha256']
    counts={}
    for protocol,n in [('A',140),('B',18)]:
        sets=[]
        for kind in ['pretrain','sft']:
            dest=ROOT/'results'/f'eval_{protocol}_{kind}'; rows=[json.loads(l) for l in (dest/'samples.jsonl').read_text().splitlines()]
            assert len(rows)==n and len({r['sample_id'] for r in rows})==n
            for r in rows:
                s=samples[r['sample_id']]; assert s['split']=='test'
                rescored=score(s,r['model_output'],eos=r['eos'],error=r['error'])
                assert all(r[k]==v for k,v in rescored.items())
                assert r['generated_tokens']==len(r['generated_ids'])
                assert not r['error']
            assert aggregate(rows)==json.loads((dest/'metrics.json').read_text())
            sets.append({r['sample_id']:r for r in rows}); counts[f'{protocol}_{kind}']=n
        assert sets[0].keys()==sets[1].keys()
        if protocol=='B':assert all(sets[0][i]['input_ids']==sets[1][i]['input_ids'] for i in sets[0])
    raw=[json.loads(l) for l in (ROOT/'results/kv_mps_v1/raw.jsonl').read_text().splitlines()]; assert len(raw)==60
    for plen in [64,256]:
        for gen in [32,128,256]:
            for cache in [False,True]:
                rr=[r for r in raw if (r['prompt'],r['generation'],r['cache'])==(plen,gen,cache)]
                assert len(rr)==5 and all(r['tokens']==gen and r['total_s']>0 for r in rr)
    assert all(r['greedy_equal'] and r['max_logit_abs_diff']<1e-3 for r in json.loads((ROOT/'results/kv_mps_v1/correctness.json').read_text()))
    dump(ROOT/'results/artifact_validation.json',{'passed':True,'formal_samples':counts,'performance_measurements':len(raw),'checks':['frozen_dataset_hash','unique_complete_samples','all_scores_recomputed','metrics_recomputed','no_inference_failures','protocol_B_identical_tokens','five_repetitions_per_cache_length_group','greedy_and_logit_correctness']})
    print('Saved experiment artifacts validated:',counts,'benchmark rows:',len(raw))
if __name__=='__main__':main()
