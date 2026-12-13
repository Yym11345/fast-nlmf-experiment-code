"""Summarise locally generated experiments for Tables 2 and 3B."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from paper_metrics import CORE, FAST, check, metrics


# task, file, key prefix, budget, trailing window, target (dB), loss-to-MSE factor
BASE = (
    ("linear", "fairness_linear_curves.npz", "", 100000, 500, -45, 1),
    ("tanh", "tanh_curves_a0.55.npz", "", 100000, 500, -45, 1),
    ("M1", "mlp_synth_baselines_curves.npz", "", 100000, 500, -19, 2),
    ("M2", "mlp_deep_curves.npz", "M2_", 50000, 500, -15, 2),
    ("M3", "mlp_deep_curves.npz", "M3_", 50000, 500, -15, 2),
    ("ETTh1", "mlp_real_baselines_curves.npz", "", 17416, 1000, -17, 2),
)


def base_rows(folder, tasks=None):
    for task, name, prefix, budget, window, target, factor in BASE:
        if tasks and task not in tasks:
            continue
        with np.load(folder / name, allow_pickle=False) as archive:
            for method in CORE:
                curve = archive[prefix + method] * factor
                check(curve.shape == (budget,), f"Unexpected budget for {task}")
                terminal, _, hit = metrics(curve, window, target)
                yield dict(task=task, method=method, target_dB=target,
                           samples_to_target=hit if hit is not None else "NR",
                           terminal_mse_dB=f"{terminal:.3f}")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def checkpoint_pair(rows, end, follow_up=False):
    first = end - 50000
    selected = [r for r in rows if int(r["N"]) in (first, end)]
    keys = {(int(r["N"]), r["method"]) for r in selected}
    check(len(selected) == 6 and keys == {(n, m) for n in (first, end) for m in CORE},
          f"Incomplete checkpoint pair ending at {end}")
    flag = "passed" if follow_up else "passes"
    field = "terminal_dB" if follow_up else "terminal_db"
    levels = [float(r[field]) for r in selected if int(r["N"]) == end]
    passed = all(r[flag] == "True" for r in selected)
    return "Yes" if passed else "No", max(levels) - min(levels)


def long_rows(folder):
    for depth in (1, 2, 3):
        count = 300 if depth == 1 else 100
        runs = [r for r in read_rows(folder / f"M{depth}" / "summary.csv")
                if int(r["runs"]) == count and int(r["depth"]) == depth]
        original, span = checkpoint_pair(runs, 400000)
        # These are also the Table 3A crossing times if within its budget.
        hits = {r["method"]: int(r["samples"]) for r in runs if int(r["N"]) == 400000}
        check(all(0 < n <= 100000 for n in hits.values()), "Crossing outside Table 3A budget")
        later = ""
        if depth == 3:
            extended = [r for r in read_rows(folder / "long" / "checkpoints.csv")
                        if int(r["runs"]) == count]
            check(all(int(r["T"]) == hits[r["method"]] for r in extended),
                  "Inconsistent depth-3 first crossings")
            later, span = checkpoint_pair(extended, 500000, follow_up=True)
        saved = {m: 100 * (1 - hits[FAST] / hits[m]) for m in CORE if m != FAST}
        yield dict(depth=depth, saved_vs_NLMS_pct=f"{saved['NLMS']:.1f}",
                   saved_vs_NLMF_pct=f"{saved['NLMF']:.1f}",
                   passed_350k_400k=original, passed_450k_500k=later,
                   final_span_dB=f"{span:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", choices=["2", "3B"])
    parser.add_argument("--folder", type=Path, help="Directory of locally generated files")
    parser.add_argument("--tasks", nargs="+", choices=[r[0] for r in BASE], help="Table 2 only")
    args = parser.parse_args()
    if args.table == "2":
        rows = list(base_rows(args.folder or Path("experiments/results"), args.tasks))
    else:
        if args.tasks:
            parser.error("--tasks applies to Table 2 only")
        rows = list(long_rows(args.folder or Path("results")))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
