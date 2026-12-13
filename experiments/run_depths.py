"""Fixed-rate core MLP comparisons from fresh initial states, through 400,000 samples."""
import argparse
import csv
import os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'

import numpy as np
from table3_falbp import network, padded, response, TARGET_DB
from rerun_kernels import deep_mse

METHODS=('NLMS','NLMF','FAST_NLMF')
COUNT={1:300,2:100,3:100}
SKIP={1:5,2:10,3:10}
STEP, ORDER, WINDOW = 0.001, 0.95, 500
CHECKS=(350_000,400_000)

def block(rng,n):
    return rng.standard_normal((n,4)),rng.standard_normal(n)*np.sqrt(1e-5)

def streams(depth):
    """Return the Table 3 stream with the original teacher and successive continuation blocks."""
    rngs=[np.random.RandomState(seed) for seed in range(5)]
    for run in range(COUNT[depth]):
        if depth==1:
            primary=np.random.RandomState(run)
            blocks=[block(primary,100_000)]
            teacher=network(primary,1,True)
            student=network(primary,1,False)
            extra=np.random.RandomState(1000+run)
            blocks.extend(block(extra,n) for n in (50_000,50_000,100_000,100_000))
        else:
            blocks=[block(r,n) for r,n in zip(rngs,(50_000,50_000,100_000,100_000,100_000))]
            # Both teacher/student pairs consume the original stream on every run.
            pairs=[(network(rngs[0],d,True),network(rngs[0],d,False)) for d in (2,3)]
            teacher,student=pairs[depth-2]
        x=np.concatenate([a for a,_ in blocks])
        y=np.concatenate([response(a,teacher)+noise for a,noise in blocks])
        yield run,x,y,*padded(student)

def compute(x,y,w,b,widths):
    out=[]
    for index in range(len(METHODS)):
        mse,wf,bf,*_=deep_mse(x,y,w,b,widths,index,STEP,ORDER)
        if not all(np.isfinite(v).all() for v in (mse,wf,bf)) or (mse<0).any():
            raise ArithmeticError('Nonfinite training result')
        out.append((mse,wf,bf))
    return tuple(np.stack(t) for t in zip(*out))

def summarise(depth,curves,skip):
    """Curves have shape (3,400000) and contain mean squared errors at each time."""
    hits=[]
    for curve in curves:
        indices=np.flatnonzero(np.convolve(curve,np.ones(WINDOW)/WINDOW,mode='valid')<=10**(TARGET_DB[depth]/10))
        hits.append(int(indices[0])+WINDOW if len(indices) else None)
    levels=[]
    for n in CHECKS:
        w=n//10
        current=10*np.log10(curves[:,n-w:n].mean(axis=1))
        prior=10*np.log10(curves[:,n-2*w:n-w].mean(axis=1))
        gap=current-current.mean()
        drift=(current-prior)*10_000/w
        eligible=(np.abs(drift)<=.05)&(np.abs(gap)<=.35)
        for i,method in enumerate(METHODS):
            levels.append(dict(depth=depth,excluded_first=skip,runs=COUNT[depth]-skip,
                               N=n,method=method,target_db=TARGET_DB[depth],samples=hits[i],
                               terminal_db=current[i],gap_db=gap[i],drift_db_10k=drift[i],
                               passes=bool(eligible[i]),all_at_checkpoint=bool(eligible.all())))
    both=all(r['passes'] for r in levels)
    for r in levels:
        r['all_at_both']=both
    return levels

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth',type=int,choices=(1,2,3),required=True)
    parser.add_argument('--out',type=Path,required=True,help='New directory for the selected depth')
    args=parser.parse_args()
    d=args.depth
    args.out.mkdir(parents=True,exist_ok=False)
    sums={skip:np.zeros((3,CHECKS[-1])) for skip in (0,SKIP[d])}
    for run,x,y,w,b,widths in streams(d):
        errors,_,_=compute(x,y,w,b,widths)
        for skip,total in sums.items():
            if run>=skip:
                total+=errors
        if (run+1)%10==0:
            print(f'Depth {d}, {run+1}/{COUNT[d]} paired runs',flush=True)
    summary=[]
    for skip,total in sums.items():
        mean=total/(COUNT[d]-skip)
        np.savez(args.out/f'curves_skip_{skip}.npz',methods=METHODS,mean_mse=mean)
        summary.extend(summarise(d,mean,skip))
    with (args.out/'summary.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

if __name__=='__main__':
    main()
