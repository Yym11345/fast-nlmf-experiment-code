"""Optional re-training of the three published M=2 core methods through 400k samples."""
import argparse
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from mlp_deep_synth import make_student_init, make_teacher, teacher_output
from rerun_kernels import deep_mse


WIDTHS = np.array([4,16,16,1])
BLOCK_SIZES = (50000,50000,100000,100000,100000)
METHODS = ("NLMS","NLMF","FAST_NLMF")


def paired_inputs(runs):
    streams = [np.random.RandomState(seed) for seed in range(5)]
    noise_scale = np.sqrt(1e-5)
    for _ in range(runs):
        blocks = [(rng.randn(size,4),noise_scale*rng.randn(size))
                  for rng,size in zip(streams,BLOCK_SIZES,strict=True)]
        original=streams[0]
        teacher=make_teacher(original,2,4,16)
        init=make_student_init(original,2,4,16)
        # Depth 3 consumed these draws in the shared original RNG stream.
        make_teacher(original,3,4,16)
        make_student_init(original,3,4,16)
        batches=[(x,teacher_output(x,teacher,2)+noise) for x,noise in blocks]
        early_x, early_y = (np.concatenate(items) for items in zip(*batches[:2],strict=True))
        weights,bias = np.zeros((3,16,16)),np.zeros((3,16))
        for layer,(w,b) in enumerate(init):
            weights[layer,:w.shape[0],:w.shape[1]]=w
            bias[layer,:len(b)]=b
        yield ((early_x,early_y),*batches[2:]),weights,bias


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path,help="New output directory")
    parser.add_argument("--runs",default=100,choices=range(1,101),type=int,metavar="1..100")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    aggregate=np.zeros((len(METHODS),400000))
    for run,(batches,w_initial,b_initial) in enumerate(paired_inputs(args.runs)):
        values,weights,bias=[],[],[]
        for index,_ in enumerate(METHODS):
            w,b=w_initial,b_initial
            parts=[]
            for x,desired in batches:
                mse,w,b,*_=deep_mse(x,desired,w,b,WIDTHS,index,.001,.95)
                parts.append(mse)
            values.append(np.concatenate(parts))
            weights.append(w)
            bias.append(b)
        aggregate+=values
        np.savez(args.out/f"{run:03}.npz",run=run,mse=values,methods=METHODS,w=weights,b=bias)
    np.savez_compressed(args.out/"ensemble_mse.npz",
                        **dict(zip(METHODS,aggregate/args.runs,strict=True)))
    print(f"Completed {args.runs} core-only paired replays into {args.out}.")


if __name__ == "__main__":
    main()
