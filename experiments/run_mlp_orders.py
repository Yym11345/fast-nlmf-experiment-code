"""Reproduce the order sweep and the later M3 checkpoints from fresh parameters."""
import argparse,csv,os
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
from table3_falbp import network,padded,response
from rerun_kernels import deep_mse
from concurrent.futures import ThreadPoolExecutor

GRID=(.50,.55,.85,.90,.95,1.)
MODEL=('NLMS','NLMF','FAST_NLMF')
PLAN=[(0,0.)]+[(method,order) for order in GRID for method in (1,2)]
CHECKS=(350000,400000,450000,500000)
def inputs(depth,length,selection=range(100)):
    seeds=[np.random.RandomState(i) for i in range(6)]
    for rid in range(100):
        xy=[]
        for rng,n in zip(seeds,[50000,50000]+([100000]*4 if length==500000 else [])):
            xy.append((rng.standard_normal((n,4)),rng.standard_normal(n)*np.sqrt(.00001)))
        pairs=[(network(seeds[0],d,True),network(seeds[0],d,False)) for d in (2,3)]
        if rid not in selection:continue
        teacher,learner=pairs[depth-2]
        x=np.concatenate([u for u,_ in xy])
        y=np.concatenate([response(u,teacher)+v for u,v in xy])
        yield rid,x,y,*padded(learner)
def fit(batch,long):
    rid,x,y,w,b,widths=batch
    data=[]
    config=[(i,.95) for i in range(3)] if long else PLAN
    for method,a in config:
        err,p,q,*_=deep_mse(x,y,w,b,widths,method,.001,a)
        if not all(np.isfinite(t).all() for t in (err,p,q)):
            raise ValueError(f'Nonfinite trajectory, run {rid}, method {method}, alpha {a}')
        data.append((err,p,q))
    out=tuple(np.stack(v) for v in zip(*data))
    if not long and not all(np.array_equal(v[0],v[-2]) for v in out):
        raise ValueError('The order-one fixed rule must reproduce NLMS')
    return rid,*out
def hit(v):
    acc=np.r_[0.,v.cumsum()]
    idx=np.flatnonzero(acc[500:]-acc[:-500]<=500*10**(-1.5))
    return 500+int(idx[0]) if len(idx) else None
def levels(arr,n):
    w=n//10
    now=10*np.log10(arr[:,n-w:n].mean(axis=1))
    prev=10*np.log10(arr[:,n-2*w:n-w].mean(axis=1))
    return now,(now-prev)*10000/w
def export(dest,name,rows):
    with (dest/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def reduce_long(v,sk):
    t=[hit(a) for a in v]
    result=[]
    for n in CHECKS:
        terminal,drift=levels(v,n)
        gaps=terminal-terminal.mean()
        ok=(np.abs(gaps)<=.35)&(np.abs(drift)<=.05)
        for m in range(3):
            result.append(dict(runs=100-sk,phase='original' if n<=400000 else 'follow_up',N=n,
                method=MODEL[m],T=t[m],terminal_dB=terminal[m],gap_dB=gaps[m],drift_dB_10k=drift[m],
                passed=bool(ok[m]),all_at_N=bool(ok.all())))
    for row in result:
        row['both_in_phase']=all(x['passed'] for x in result if x['phase']==row['phase'])
    return result
def reduce_alpha(depth,means,sk,ts,tails):
    terminal,drift=levels(means,100000)
    n=len(ts)
    ids=np.random.default_rng(20261212).integers(0,n,(2000,n))
    points=[hit(v) for v in means]
    intervals=10*np.log10(tails[ids].mean(axis=1))
    ensemble=[];pairs=[]
    for k,(method,a) in enumerate(PLAN):
        t=ts[:,k]
        ensemble.append(dict(depth=depth,runs=n,alpha=a or '',method=MODEL[method],T=points[k],
            n_hit=int((t>0).sum()),median_hit_T=np.median(t[t>0]) if (t>0).any() else None,
            terminal_dB=terminal[k],drift_dB_10k=drift[k]))
        if method!=2:continue
        for j in (0,k-1):
            b=ts[:,j]
            both=(t>0)&(b>0)
            lo,hi=np.percentile(intervals[:,k]-intervals[:,j],[2.5,97.5])
            pct=100*(1-points[k]/points[j]) if points[k] and points[j] else None
            pairs.append(dict(depth=depth,runs=n,alpha=a,baseline=MODEL[PLAN[j][0]],
                T_fast=points[k],T_baseline=points[j],saved_pct=pct,
                fast_first=int(((t<b)&both).sum()),tie=int(((t==b)&both).sum()),base_first=int(((t>b)&both).sum()),
                fast_only=int(((t>0)&(b<0)).sum()),base_only=int(((t<0)&(b>0)).sum()),neither=int(((t<0)&(b<0)).sum()),
                delta_dB=terminal[k]-terminal[j],bootstrap_low=lo,bootstrap_high=hi))
    return ensemble,pairs
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['M2-alpha','M3-alpha','M3-long'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4,choices=range(1,13))
    args=parser.parse_args()
    dest=args.out
    dest.mkdir(parents=True,exist_ok=False)
    d=int(args.task[1]);long=args.task=='M3-long'
    n=500000 if long else 100000
    k=3 if long else len(PLAN)
    sums={s:np.zeros((k,n)) for s in (0,10)}
    hits=np.zeros((100,k),dtype=int)
    tails=np.empty((100,k))
    batches=inputs(d,n)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0,100,args.workers):
            pending=[pool.submit(fit,next(batches),long) for _ in range(start,min(start+args.workers,100))]
            for job in pending:
                rid,err,_,_=job.result()
                for skip in sums:
                    if rid>=skip:sums[skip]+=err
                if not long:
                    hits[rid]=[hit(x) or -1 for x in err]
                    tails[rid]=err[:,-10000:].mean(axis=1)
                if (rid+1)%10==0:print(args.task,rid+1,'/100',flush=True)
    summ=[];pairs=[]
    for skip in sums:
        curves=sums[skip]/(100-skip)
        if long:
            summ.extend(reduce_long(curves,skip))
        else:
            a,b=reduce_alpha(d,curves,skip,hits[skip:],tails[skip:])
            summ.extend(a);pairs.extend(b)
    export(dest,'checkpoints' if long else 'ensemble',summ)
    if pairs:export(dest,'paired',pairs)
if __name__=='__main__':main()
