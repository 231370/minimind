"""Stratified byte-window sampling, not uniform rows. ~24MiB, never full file."""
import subprocess,json,random,hashlib,time
from pathlib import Path
from experiments.common import dump,sha256
REV='312afb4f76391145c6902f765bb51691c09a12f5'
SIZE=1739201170
URL=f'https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/{REV}/sft_t2t_mini.jsonl'
def main():
    root=Path('.cache/task08');root.mkdir(parents=True,exist_ok=True);rng=random.Random(808);rows=[];windows=[]
    for i in range(16):
        width=1572864;lo=i*SIZE//16;hi=(i+1)*SIZE//16-width;start=rng.randrange(lo,hi)
        p=root/f'window-{i}.bin';head=root/f'headers-{i}.txt'
        if not p.exists():
            subprocess.run(['curl','--fail','-sS','-L','--max-time','60','--max-filesize',str(width+1024),'-r',f'{start}-{start+width-1}','-D',str(head),'-o',str(p),URL],check=True)
        b=p.read_bytes()
        if len(b)!=width:raise ValueError('range not honored')
        lines=b.split(b'\n')[1:-1];valid=[]
        for l in lines:
            try:valid.append(json.loads(l))
            except (ValueError,UnicodeError):pass
        rows.extend(valid);windows.append(dict(start=start,end=start+width-1,sha256=sha256(p),complete_rows=len(valid)))
    rng.shuffle(rows);rows=rows[:10000]
    p=root/'sft_sample.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    dump('results/phase2/task08c_data_audit/source.json',dict(source=URL,revision=REV,file_size=SIZE,reported_lfs_sha256='abb1e76b2056e14728beb78db96b7b3c491a0bef1ed3e34a9b381b28f29fa518',acquired_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),seed=808,windows=windows,samples=len(rows),sample_sha256=sha256(p),historical_identity_confirmed=False,limitation='One randomized 1.5MiB byte window in each of 16 equal-size strata. Boundary lines discarded; clusters locally correlated; long lines slightly less likely; not uniform row sample; public current version unverified against historical training. Raw sample ignored by git.'))
    print(len(rows),flush=True)
if __name__=='__main__':main()
