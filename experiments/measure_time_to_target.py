"""Time the original NumPy trainers through the first target crossing."""
# Imports that configure one BLAS thread before loading NumPy.
from deep_workloads import atomic_npz, deep_input, train_mlp_deep

from collections import Counter
from itertools import islice, permutations
import argparse
from pathlib import Path
import json
import os
import platform
import sys
from time import get_clock_info, perf_counter_ns

import numpy as np
from numba import njit
from numba import __version__ as numba_version

import mlp_synth_baselines as shallow
import sweep_fairness_linear as linear
from rerun_kernels import deep_mse, signed_power
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_metrics as stats

RUNS, WARMUP, WINDOW = 30, 2000, 500
TASKS = {
    "linear": dict(N=100000, mu=.005, alpha=.5, eps=1e-12, target_dB=-45),
    "M1_base": dict(N=100000, mu=1e-4, alpha=.95, eps=1e-6, target_dB=-19),
    "M2_base": dict(N=50000, mu=1e-4, alpha=.95, eps=1e-6, target_dB=-15),
}


@njit
def linear_locator(x, desired, w_initial, method):
    """Untimed location of the crossing. Timed code is sweep_fairness_linear."""
    w = w_initial.copy()
    mse = np.empty(len(desired))
    signal = np.empty(len(w))
    for i in range(len(desired)):
        prediction = 0.0
        for j in range(len(w)):
            prediction += w[j]*x[i,j]
        error = desired[i]-prediction
        mse[i] = error*error
        qx, qe = 1.0, 1.0
        if method == 1:
            qx, qe = 0.5, 1.5
        elif method == 2:
            beta = 0.5*(1.0+mse[i]/(1.0+mse[i]))
            qx, qe = 1.5-beta, 0.5+beta
        energy = 0.0
        for j in range(len(w)):
            signal[j] = signed_power(x[i,j],qx)
            energy += signal[j]*signal[j]
        for j in range(len(w)):
            w[j] += 0.005*signed_power(error,qe)*signal[j]/(energy+1e-12)
    return mse


def pack(init):
    widths = np.array([init[0][0].shape[1]] + [len(b) for _,b in init])
    weights = np.zeros((len(init),16,16))
    bias = np.zeros((len(init),16))
    for i, (w,b) in enumerate(init):
        weights[i,:w.shape[0],:w.shape[1]] = w
        bias[i,:len(b)] = b
    return weights,bias,widths


def workloads(task):
    """One data stream and initial state per pair in the historical draw order."""
    rng = np.random.RandomState(0)
    settings = TASKS[task]
    n = settings["N"]
    if task == "linear":
        for run in range(RUNS):
            teacher = 2*rng.randn(4)
            x = rng.randn(n,4)
            desired = x@teacher + np.sqrt(1e-5)*rng.randn(n)
            initial = 10*rng.randn(4)
            yield run,x,desired,initial,None
    elif task == "M1_base":
        for run in range(RUNS):
            x,desired,w1,b1,w2,b2 = shallow.make_run(rng,n)
            init = (w1,b1,w2,b2)
            packed = pack([(w1,b1),(w2[None,:],np.array([b2]))])
            yield run,x,desired,init,packed
    else:
        stream = ((run,x[:n],desired[:n],init,(w,b,widths))
                  for run,depth,x,desired,w,b,widths,init in deep_input() if depth == 2)
        yield from islice(stream,RUNS)


def first_hit(mse, settings):
    return stats.metrics(mse,WINDOW,settings["target_dB"])[2]


def numpy_trainer(task, index, x, desired, init, steps):
    method = stats.CORE[index]
    px, pd = x[:steps],desired[:steps]
    s = TASKS[task]
    if task == "linear":
        linear.N = steps
        args = (px,pd,init,s["mu"])
        if index != 0:
            args += (s["alpha"],)
        return linear.RUNNERS[method], args, {}, 1
    kwargs = dict(mu=s["mu"],alpha=s["alpha"],eps=s["eps"],mode=method)
    if task == "M1_base":
        return shallow.train_mlp_bp, (px,pd,*init), kwargs, 2
    return train_mlp_deep, (px,pd,init), kwargs, 2


def call(trainer, timed=False):
    fn,args,kwargs,scale = trainer
    if timed:
        begin = perf_counter_ns()
        curve = fn(*args,**kwargs)
        cost = perf_counter_ns()-begin
    else:
        curve = fn(*args,**kwargs)
        cost = None
    return scale*curve,cost


def plan(task, x, desired, init, packed):
    s = TASKS[task]
    planned = []
    for i in range(len(stats.CORE)):
        if task == "linear":
            mse = linear_locator(x,desired,init,i)
        else:
            mse = deep_mse(x,desired,*packed,i,s["mu"],s["alpha"])[0]
        hit = first_hit(mse,s)
        planned.append((hit,mse))
    return planned


def measure(task, index, workload, anticipated):
    _,x,desired,init,_ = workload
    s = TASKS[task]
    hit,reference = anticipated
    steps = hit if hit is not None else s["N"]
    observed,elapsed = call(numpy_trainer(task,index,x,desired,init,steps),timed=True)
    crossing = first_hit(observed,s)
    if crossing != hit or not np.allclose(observed,reference[:steps],rtol=1e-7,atol=1e-11):
        # Determine the exact prefix with the original implementation if it
        # differs from the numerical locator, then time that prefix fresh.
        reference,_ = call(numpy_trainer(task,index,x,desired,init,s["N"]))
        hit = first_hit(reference,s)
        steps = hit if hit is not None else s["N"]
        observed,elapsed = call(numpy_trainer(task,index,x,desired,init,steps),timed=True)
        stats.check(first_hit(observed,s)==hit and np.array_equal(observed,reference[:steps]),
                    (task,index,"replayed prefix differed"))
        print(f"{task} run {workload[0]} {stats.CORE[index]} used the NumPy locator.",flush=True)
    return observed, elapsed, (-1 if hit is None else hit)


def orders(task_index):
    # Every possible ordering appears once per block of six. Shuffle those blocks
    # with a fixed independent seed, preserving exact balance across time slots.
    rng = np.random.RandomState(2026+task_index)
    possible = list(permutations(range(len(stats.CORE))))
    result = [possible[i] for _ in range(RUNS//len(possible)) for i in rng.permutation(len(possible))]
    stats.check(set(Counter(result).values())=={5}, "Timing order imbalance")
    return result


def series(root, task, index):
    folder = root/task
    folder.mkdir(exist_ok=True)
    stream = iter(workloads(task))
    first = next(stream)
    _,x,desired,init,_ = first
    for _ in range(3):
        for method in range(len(stats.CORE)):
            call(numpy_trainer(task,method,x,desired,init,WARMUP))
    from itertools import chain
    for workload,order in zip(chain([first],stream),orders(index),strict=True):
        run,x,desired,init,packed = workload
        path = folder/f"{run:03}.npz"
        stats.check(not path.exists(), f"Timing already recorded for {task}/{run}")
        predicted = plan(task,x,desired,init,packed)
        times, hits, traces = [0]*3,[-1]*3,[None]*3
        for method in order:
            traces[method],times[method],hits[method] = measure(task,method,workload,predicted[method])
        for a in traces[1:]:
            stats.check(a[0]==traces[0][0], (task,run,"unpaired initial error"))
        atomic_npz(path,run=run,order=order,elapsed_ns=times,hits=hits,
                   **{m:v for m,v in zip(stats.CORE,traces)})
        if (run+1)%5 == 0:
            print(f"{task} {run+1}/{RUNS} paired runs timed",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New timing output directory")
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=False)
    protocol = dict(tasks=TASKS, methods=stats.CORE, runs=RUNS, warmup_steps=WARMUP,
                    warmup_passes=3, window=WINDOW, solver_seed=0, order_seed=2026,
                    platform=platform.platform(), cpu=platform.processor(),
                    logical_cpu=os.cpu_count(), python=sys.version, numpy=np.__version__,
                    numba=numba_version, timer=dict(vars(get_clock_info("perf_counter"))))
    (root/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    for index,task in enumerate(TASKS):
        series(root,task,index)


if __name__ == "__main__":
    main()
