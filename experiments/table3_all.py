"""Recompute the full fixed-budget Table 3, including its gap references."""
# Import the paired generator first to configure BLAS before importing NumPy.
from table3_falbp import ALPHA, MU, N, RUNS, TARGET_DB, WINDOW, crossing, paired_inputs

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from rerun_kernels import deep_mse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_metrics as stats

# Indices correspond to the method dispatch in deep_mse. Use all six methods
# at depths 2 and 3. The depth-1 comparison contains only the first four.
METHODS = (*stats.CORE, "Wang2017-online", "MOMENTUM", "ADAM")
RATES = (0.001, 0.001, 0.001, MU, 3e-5, 1e-5)


def evaluate():
    sums = {d: np.zeros((4 if d == 1 else 6, N)) for d in RUNS}
    reached = {d: np.zeros(len(curves), dtype=int) for d, curves in sums.items()}
    counts = dict.fromkeys(RUNS, 0)
    for run, depth, x, desired, w, b, widths in paired_inputs():
        stats.check(run == counts[depth], "Unexpected run order")
        for i, total in enumerate(sums[depth]):
            mse = deep_mse(x, desired, w, b, widths, i, RATES[i], ALPHA)[0]
            stats.check(mse.shape == (N,) and np.isfinite(mse).all() and (mse >= 0).all(),
                        f"Invalid trajectory at depth {depth}, run {run}, {METHODS[i]}")
            total += mse
            reached[depth][i] += int(crossing(mse, TARGET_DB[depth]) is not None)
        counts[depth] += 1
        if (run + 1) % 10 == 0:
            print(f"Depth {depth}, {run + 1}/{RUNS[depth]} runs", file=sys.stderr)

    stats.check(counts == RUNS, "Incomplete comparison")
    rows = []
    for depth, totals in sums.items():
        curves = totals / RUNS[depth]
        target = TARGET_DB[depth]
        metrics = [stats.metrics(curve, WINDOW, target) for curve in curves]
        reference = np.mean([level for level, _, _ in metrics[:len(stats.CORE)]])
        for index, (level, drift, hit) in enumerate(metrics):
            rows.append(dict(depth=depth, method=METHODS[index], mu=RATES[index],
                             runs=counts[depth], N=N, window=WINDOW, target_dB=target,
                             n_reached=reached[depth][index], samples_to_target=hit,
                             final_mse_dB=level, reference_dB=reference,
                             gap_dB=level - reference, drift_dB_10k=drift))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true",
                        help="Train every Table 3 method and print CSV to standard output")
    if not parser.parse_args().run:
        parser.print_help()
        return
    rows = evaluate()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
