"""Run the paired two-hidden-layer normalisation comparison in Section 5.3.1."""
import argparse
from pathlib import Path
import sys

from deep_workloads import deep_input

import numpy as np
from ablation_kernel import ablation_mse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paper_metrics import metrics, write


SAMPLES, WINDOW, TARGET_DB = 50_000, 500, -15
METHODS = ("full", "without_normalisation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ensemble = np.zeros((len(METHODS), SAMPLES))
    rows = []
    for run, depth, x, desired, weights, bias, widths, _ in deep_input():
        if depth != 2:
            continue
        for index, normalise in enumerate((True, False)):
            mse = ablation_mse(x[:SAMPLES], desired[:SAMPLES], weights, bias, widths, True, normalise)
            terminal, drift, first_hit = metrics(mse, WINDOW, TARGET_DB)
            rows.append(dict(run=run, method=METHODS[index], terminal_mse_db=terminal,
                             drift_db_per_10000=drift, samples_to_target=first_hit))
            ensemble[index] += mse
    count = len(rows) // len(METHODS)
    np.savez_compressed(args.out / "ensemble_mse.npz", **dict(zip(METHODS, ensemble / count, strict=True)))
    write(args.out / "paired_metrics.csv", rows)


if __name__ == "__main__":
    main()
