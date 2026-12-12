"""Reproduce the three online FAL-BP rows in Table 3 using synthetic data."""
import argparse
import csv
import math
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from wang_kernel import wang_mse

N = 100_000
WINDOW = 500
MU = 0.0003
ALPHA = 0.95
RUNS = {1: 300, 2: 100, 3: 100}
TARGET_DB = {1: -19, 2: -15, 3: -15}
# Means of the unrounded terminal dB levels of NLMS-BP, NLMF-BP and
# Fast NLMF-BP. Used only in the Gap column, after all FAL-BP runs.
CORE_MEAN_DB = {1: -21.816711178471138, 2: -18.978734021742884, 3: -17.03833634855827}


def network(rng, depth, teacher):
    """Draw layer parameters in forward order, weights before biases."""
    scale = 0.5 if teacher else 0.2
    layers = []
    for layer in range(depth):
        width = 4 if layer == 0 else 16
        w = scale * rng.randn(16, width)
        b = scale * rng.randn(16) if teacher else np.zeros(16)
        layers.append((w, b))
    layers.append((scale * rng.randn(1, 16) / np.sqrt(16), np.zeros(1)))
    return layers


def response(x, teacher):
    a = x
    for w, b in teacher[:-1]:
        a = np.tanh(a @ w.T + b)
    w, b = teacher[-1]
    return (a @ w.T + b)[:, 0]


def padded(student):
    """The kernel uses only the active entries specified by widths."""
    count = len(student)
    widths = np.array([4] + [16] * (count - 1) + [1])
    weights = np.zeros((count, 16, 16))
    biases = np.zeros((count, 16))
    for layer, (w, b) in enumerate(student):
        weights[layer, :w.shape[0], :w.shape[1]] = w
        biases[layer, :len(b)] = b
    return weights, biases, widths


def paired_inputs():
    """Use the draw order and seed schedule of the fixed-budget comparison."""
    for run in range(RUNS[1]):
        rng = np.random.RandomState(run)
        x = rng.randn(N, 4)
        noise = np.sqrt(1e-5) * rng.randn(N)
        teacher = network(rng, 1, True)
        student = network(rng, 1, False)
        desired = response(x, teacher) + noise
        yield run, 1, x, desired, *padded(student)

    first = np.random.RandomState(0)
    second = np.random.RandomState(1)
    for run in range(RUNS[2]):
        x1 = first.randn(N // 2, 4)
        noise1 = np.sqrt(1e-5) * first.randn(N // 2)
        x2 = second.randn(N // 2, 4)
        noise2 = np.sqrt(1e-5) * second.randn(N // 2)
        x = np.concatenate((x1, x2))
        for depth in (2, 3):
            teacher = network(first, depth, True)
            student = network(first, depth, False)
            desired = np.concatenate((response(x1, teacher) + noise1,
                                      response(x2, teacher) + noise2))
            yield run, depth, x, desired, *padded(student)


def crossing(mse, target_db):
    moving = np.convolve(mse, np.ones(WINDOW) / WINDOW, mode="valid")
    hits = np.flatnonzero(moving <= 10 ** (target_db / 10))
    return int(hits[0]) + WINDOW if hits.size else None


def summarise(depth, total, count, reached):
    if count != RUNS[depth]:
        raise ValueError("Incomplete ensemble")
    curve = total / count
    terminal = 10 * math.log10(curve[-10_000:].mean())
    previous = 10 * math.log10(curve[-20_000:-10_000].mean())
    return dict(depth=depth, method="FAL-BP", mu=MU, runs=count, N=N,
                target_dB=TARGET_DB[depth], n_reached=reached,
                samples_to_target=crossing(curve, TARGET_DB[depth]),
                final_mse_dB=terminal, gap_dB=terminal - CORE_MEAN_DB[depth],
                drift_dB_10k=terminal - previous)


def evaluate():
    sums = {depth: np.zeros(N) for depth in RUNS}
    counts = dict.fromkeys(RUNS, 0)
    reached = dict.fromkeys(RUNS, 0)
    for run, depth, x, desired, weights, biases, widths in paired_inputs():
        if run != counts[depth]:
            raise ValueError("Unexpected run order")
        mse, wf, bf = wang_mse(x, desired, weights, biases, widths, MU, ALPHA)
        if mse.shape != (N,) or (mse < 0).any() or not all(
                np.isfinite(a).all() for a in (mse, wf, bf)):
            raise ArithmeticError(f"Invalid trajectory at depth {depth}, run {run}")
        sums[depth] += mse
        reached[depth] += int(crossing(mse, TARGET_DB[depth]) is not None)
        counts[depth] += 1
    return [summarise(d, sums[d], counts[d], reached[d]) for d in RUNS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true",
                        help="Run the full 500 trajectories and print CSV to standard output")
    if not parser.parse_args().run:
        parser.print_help()
        return
    rows = evaluate()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
