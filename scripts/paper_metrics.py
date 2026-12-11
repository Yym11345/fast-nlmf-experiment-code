"""Shared float64 statistics for the published comparisons."""
import csv
import math

import numpy as np

CORE = ("NLMS", "NLMF", "FAST_NLMF")
FAST = CORE[-1]
FLAT, BAND = 0.05, 0.35


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def write(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def db(x):
    check(np.isfinite(x) and x > 0, f"Invalid mean square: {x}")
    return 10 * math.log10(x)


def metrics(mse, window, target):
    """Complete trailing windows. T counts processed samples, starting at 1."""
    n = len(mse)
    check(n >= max(window, 10) and np.isfinite(mse).all() and (mse >= 0).all(),
          "Invalid MSE trajectory")
    cut, prev = 9 * n // 10, 8 * n // 10
    last = db(mse[cut:].mean())
    drift = (last - db(mse[prev:cut].mean())) * 10000 / (n - cut)
    moving = np.convolve(mse, np.ones(window) / window, mode="valid")
    indices = np.flatnonzero(moving <= 10 ** (target / 10))
    return last, drift, int(indices[0]) + window if indices.size else None


def fairness(summary, groups=("linear", "M1_candidate", "M2_candidate", "M3_candidate")):
    result = []
    for group in groups:
        rows = [r for r in summary if r["group"] == group]
        ref = np.mean([r["final_mse_dB"] for r in rows if r["method"] in CORE])
        core_flat = all(abs(r["drift_dB_10k"]) <= FLAT for r in rows if r["method"] in CORE)
        for r in rows:
            gap = r["final_mse_dB"] - ref
            flat = abs(r["drift_dB_10k"]) <= FLAT
            result.append(dict(group=group, method=r["method"], reference_dB=ref,
                               final_mse_dB=r["final_mse_dB"], gap_dB=gap, in_band=abs(gap)<=BAND,
                               drift_dB_10k=r["drift_dB_10k"], flat=flat, core_flat=core_flat,
                               eligible=bool(core_flat and flat and abs(gap)<=BAND)))
    return result
