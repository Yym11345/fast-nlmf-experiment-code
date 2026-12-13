"""Reproduce Section 5.6 time to target for 100 matched two-hidden-layer runs."""
# deep_workloads sets a single BLAS thread before importing NumPy.
from deep_workloads import atomic_npz, deep_input, train_mlp_deep

import argparse
import hashlib
import json
import os
import platform
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path
from time import get_clock_info

import numpy as np
from measure_time_to_target import WARMUP, call, deep_mse, stats

TASK = "M2_matched"
RUNS, BUDGET, WINDOW, TARGET_DB = 100, 100_000, 500, -15
MU, ALPHA, EPS = 0.001, 0.95, 1e-6
ORDER_SEED, WARMUP_PASSES = 2028, 3


def quartiles(values):
    return tuple(np.percentile(values, [25, 50, 75]))


def locate(x, desired, w, b, widths, method):
    """Locate the first full window outside the timed region.

    Continue with the preceding block's final parameters. Retain errors
    across boundaries so the crossing window can straddle two blocks.
    """
    trace = np.empty(BUDGET)
    block = 8192
    for start in range(0, BUDGET, block):
        end = min(start + block, BUDGET)
        errors, w, b, *_ = deep_mse(x[start:end], desired[start:end], w, b,
                                    widths, method, MU, ALPHA)
        trace[start:end] = errors
        hit = stats.metrics(trace[:end], WINDOW, TARGET_DB)[2]
        if hit is not None:
            return hit, trace[:hit]
    raise ValueError(f"{stats.CORE[method]} missed the target within {BUDGET} steps")


def steady_state_check(directory):
    """Optional independent check using all outputs from replay_m2_core.py."""
    expected = {}
    total = np.zeros((len(stats.CORE), 400_000))
    for run in range(RUNS):
        with np.load(directory / f"{run:03}.npz", allow_pickle=False) as archive:
            stats.check(int(archive["run"]) == run and tuple(archive["methods"]) == stats.CORE,
                        f"Unexpected core replay for run {run}")
            errors = archive["mse"]
            stats.check(errors.shape == total.shape and np.isfinite(errors).all()
                        and (errors >= 0).all(), f"Invalid 400k trajectory for run {run}")
            total += errors
            for name, trace in zip(stats.CORE, errors, strict=True):
                expected[run, name] = stats.metrics(trace[:BUDGET], WINDOW, TARGET_DB)[2]
    ensemble = total / RUNS
    with np.load(directory / "ensemble_mse.npz", allow_pickle=False) as saved:
        for name, curve in zip(stats.CORE, ensemble, strict=True):
            np.testing.assert_allclose(curve, saved[name], rtol=1e-12, atol=0)
    for n in (350_000, 400_000):
        metrics = [stats.metrics(curve[:n], WINDOW, TARGET_DB) for curve in ensemble]
        mean_db = np.mean([level for level, _, _ in metrics])
        stats.check(all(abs(drift) <= stats.FLAT and abs(level - mean_db) <= stats.BAND
                        for level, drift, _ in metrics), f"Steady-state check failed at {n}")
    return expected


def timing_orders():
    """Use each permutation 16 or 17 times, with positions balanced within one."""
    rng = np.random.RandomState(ORDER_SEED)
    choices = list(permutations(range(len(stats.CORE))))
    first = choices[rng.randint(len(choices))]
    candidates = [order for order in choices if all(a != b for a, b in zip(first, order))]
    second = candidates[rng.randint(len(candidates))]
    orders = [choices[i] for _ in range(16) for i in rng.permutation(len(choices))]
    remaining = [order for order in choices if order not in (first, second)]
    orders.extend(remaining[i] for i in rng.permutation(len(remaining)))
    assert len(orders) == RUNS and set(Counter(orders).values()) == {16, 17}
    for method in range(len(stats.CORE)):
        assert set(Counter(order.index(method) for order in orders).values()) == {33, 34}
    return orders


def trainer(method, x, desired, init, steps):
    # The original trainer records half squared error; restore squared error
    # outside the timed interval, as in the existing Section 5.6 measurement.
    return train_mlp_deep, (x[:steps], desired[:steps], init), dict(
        mu=MU, alpha=ALPHA, eps=EPS, mode=method
    ), 2


def verify_and_summarise(results, expected, orders):
    rows, pairs = [], []
    root = results / "prefixes"
    assert [path.stem for path in sorted(root.glob("*.npz"))] == [
        f"{run:03}" for run in range(RUNS)
    ]
    for run, order in enumerate(orders):
        with np.load(root / f"{run:03}.npz", allow_pickle=False) as archive:
            assert int(archive["run"]) == run and tuple(archive["order"]) == order
            elapsed, hits = archive["elapsed_ns"], archive["hits"]
            assert elapsed.shape == hits.shape == (3,) and np.all(elapsed > 0)
            assert all(archive[method][0] == archive[stats.CORE[0]][0] for method in stats.CORE)
            for index, method in enumerate(stats.CORE):
                trace = archive[method]
                hit = expected[run, method]
                means = np.lib.stride_tricks.sliding_window_view(trace, WINDOW).mean(axis=1)
                hits_from_saved = np.flatnonzero(means <= 10.0 ** (TARGET_DB / 10))
                assert len(hits_from_saved) and int(hits_from_saved[0]) + WINDOW == hit
                assert len(trace) == int(hits[index]) == hit
                assert stats.metrics(trace, WINDOW, TARGET_DB)[2] == hit
                rows.append(dict(run=run, method=method, order_position=order.index(index) + 1,
                                 samples_to_target=hit, elapsed_ns=int(elapsed[index]),
                                 elapsed_ms=int(elapsed[index]) / 1e6))
            for i, baseline in enumerate(stats.CORE[:-1]):
                pairs.append(dict(run=run, baseline=baseline,
                                  baseline_samples=int(hits[i]), fast_samples=int(hits[2]),
                                  baseline_ns=int(elapsed[i]), fast_ns=int(elapsed[2]),
                                  baseline_over_fast_samples=hits[i] / hits[2],
                                  baseline_over_fast_time=elapsed[i] / elapsed[2]))

    methods = []
    for method in stats.CORE:
        selected = [row for row in rows if row["method"] == method]
        s1, sm, s3 = quartiles([row["samples_to_target"] for row in selected])
        t1, tm, t3 = quartiles([row["elapsed_ms"] for row in selected])
        methods.append(dict(method=method, runs=RUNS, reached=len(selected),
                            first_window=sum(row["samples_to_target"] == WINDOW for row in selected),
                            median_samples=sm, q1_samples=s1, q3_samples=s3,
                            median_ms=tm, q1_ms=t1, q3_ms=t3))
    comparisons = []
    for baseline in stats.CORE[:-1]:
        selected = [row for row in pairs if row["baseline"] == baseline]
        t1, tm, t3 = quartiles([row["baseline_over_fast_time"] for row in selected])
        s1, sm, s3 = quartiles([row["baseline_over_fast_samples"] for row in selected])
        comparisons.append(dict(baseline=baseline, both_reached=len(selected),
                                fast_faster=sum(row["baseline_ns"] > row["fast_ns"] for row in selected),
                                fast_fewer_samples=sum(row["baseline_samples"] > row["fast_samples"] for row in selected),
                                median_baseline_over_fast_time=tm, q1_time=t1, q3_time=t3,
                                median_baseline_over_fast_samples=sm, q1_samples=s1, q3_samples=s3))
    for name, table in (("per_run", rows), ("method_summary", methods),
                        ("paired_runs", pairs), ("paired_summary", comparisons)):
        stats.write(results / f"{name}.csv", table)
    print("Verified 300 timed prefixes against independent window crossings and untimed hits.")
    for row in methods + comparisons:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--steady-dir", type=Path,
                        help="Also verify all 100 runs from replay_m2_core.py")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so all timing checks are enabled")
    results = args.out
    if results.exists():
        parser.error("--out must be a new directory")
    long_hits = steady_state_check(args.steady_dir) if args.steady_dir else None
    expected = {}
    orders = timing_orders()
    results.mkdir(parents=True, exist_ok=False)
    root = results / "prefixes"
    root.mkdir()
    protocol = dict(
        task=TASK, architecture=[4, 16, 16, 1], methods=stats.CORE, runs=RUNS,
        mu=MU, alpha=ALPHA, eps=EPS, target_db=TARGET_DB, window=WINDOW,
        replay_budget=BUDGET, steady_checkpoints=[350_000, 400_000] if long_hits else [],
        solver_seed=0, extension_seed=1, order_seed=ORDER_SEED, warmup_steps=WARMUP,
        warmup_passes=WARMUP_PASSES, measurements_per_method_per_run=1,
        call="original NumPy training prefix with initialization, prediction, update and error recording",
        dtype="float64", platform=platform.platform(), cpu=platform.processor(),
        logical_cpu=os.cpu_count(), python=sys.version, numpy=np.__version__,
        blas_threads={key: os.environ[key] for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
        timer=vars(get_clock_info("perf_counter")),
        locator="untimed compiled core updates",
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (results / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    for run, depth, x, desired, w, b, widths, init in deep_input():
        if depth != 2:
            continue
        assert tuple(widths) == (4, 16, 16, 1) and len(x) == BUDGET
        hits, reference = [], []
        for index, method in enumerate(stats.CORE):
            hit, trace = locate(x, desired, w, b, widths, index)
            if long_hits is not None:
                stats.check(hit == long_hits[run, method], f"Replay mismatch at {run}, {method}")
            expected[run, method] = hit
            hits.append(hit)
            reference.append(trace)
        if run == 0:
            for _ in range(WARMUP_PASSES):
                for method in stats.CORE:
                    call(trainer(method, x, desired, init, WARMUP))
        traces, elapsed = [None] * 3, [0] * 3
        for m in orders[run]:
            hit = hits[m]
            trace, elapsed[m] = call(trainer(stats.CORE[m], x, desired, init, hit), timed=True)
            assert stats.metrics(trace, WINDOW, TARGET_DB)[2] == hit
            np.testing.assert_allclose(trace, reference[m], rtol=1e-7, atol=1e-11,
                                       err_msg=f"Run {run}, {stats.CORE[m]}")
            traces[m] = trace
        atomic_npz(root / f"{run:03}.npz", run=run, order=orders[run], hits=hits,
                   elapsed_ns=elapsed, **dict(zip(stats.CORE, traces, strict=True)))
        if (run + 1) % 10 == 0:
            print(f"{run+1}/{RUNS} matched pairs timed.", flush=True)
    verify_and_summarise(results, expected, orders)


if __name__ == "__main__":
    main()
