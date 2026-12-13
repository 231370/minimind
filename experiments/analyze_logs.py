import re
import json
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.common import ROOT, dump, sha256

def main():
    summaries={}; pattern=r'Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\), loss: ([\d.]+).*?lr: ([\d.]+), epoch_time: ([\d.]+)min'
    for name in ['pretrain','sft']:
        p=ROOT/'minimind_assets/logs'/f'{name}.log'; matches=re.findall(pattern,p.read_text()); rows=[]
        for epoch,epochs,step,iters,loss,lr,eta in matches:
            rows.append({'epoch':int(epoch),'epochs':int(epochs),'step':int(step),'iters':int(iters),'global_microbatch':(int(epoch)-1)*int(iters)+int(step),'loss':float(loss),'lr':float(lr),'eta_remaining_min':float(eta)})
        dest=ROOT/'results/training'; dest.mkdir(parents=True,exist_ok=True)
        with (dest/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n"); w.writeheader(); w.writerows(rows)
        fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
        axes[0].plot([r['global_microbatch'] for r in rows],[r['loss'] for r in rows],alpha=.3,label='logged batch loss')
        smooth=[sum(r['loss'] for r in rows[max(0,i-49):i+1])/len(rows[max(0,i-49):i+1]) for i in range(len(rows))]
        axes[0].plot([r['global_microbatch'] for r in rows],smooth,label='50 logged-point moving mean'); axes[0].set_ylabel('Loss'); axes[0].legend()
        axes[1].plot([r['global_microbatch'] for r in rows],[r['lr'] for r in rows]); axes[1].set(xlabel='Microbatch step (not optimizer step)',ylabel='Learning rate'); fig.suptitle(name); fig.tight_layout(); fig.savefig(dest/f'{name}.png'); plt.close(fig)
        summaries[name]={'source':str(p.relative_to(ROOT)),'source_sha256':sha256(p),'logged_points':len(rows),'first':rows[0],'last':rows[-1],'reached_final_batch':rows[-1]['epoch']==rows[-1]['epochs'] and rows[-1]['step']==rows[-1]['iters'],'actual_training_duration':'unknown: epoch_time is ETA, not elapsed time','nonfinite_loss':sum(not (r['loss']<float('inf')) for r in rows)}
    timings={}
    for name,cell in [('pretrain',10),('sft',7)]:
        path=ROOT/'minimind_assets/notebooks'/('minimind-'+name+'.ipynb')
        nb=json.loads(path.read_text()); c=nb['cells'][cell]
        timings[name]={'cell_index':cell,'metadata':c.get('metadata',{}),'notebook_sha256':sha256(path),'interpretation':'Notebook training cell wall time includes launch, setup and tee I/O; not isolated GPU training time.'}
    dump(ROOT/'results/training/notebook_timing.json',timings)
    dump(ROOT/'results/training/summary.json',summaries)
if __name__=='__main__': main()
