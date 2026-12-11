"""
run_mu1e3.py

Formal run for Section 5.3 at mu = 1e-3, the largest step size at which all
three adaptive rules are stable and actually converged (slopes ~0 in
`adaptive_mu_sweep.py`); Fast NLMF degrades from mu = 1e-1 and collapses at
3e-1.  At this mu the three rules land within 0.5 dB of each other, so the
speed comparison is made at matched steady state.

All five rules share mu = 1e-3, the same data and the same initialisation per
run, so the comparison is paired.  Momentum and Adam are included at this mu so
that the matched-step-size picture is complete; their own tuned mu is covered
by the separate scan.

Per-run results are written incrementally, so the run can be stopped at any
point and the paired statistics are still complete up to that run index.
"""
import sys
import time
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mlp_synth_baselines as M

np.seterr(all="ignore")

N = 100000
MONTE = 300
MU = 1e-3
CHECKPOINT = 25
TARGETS = [-20.0, -22.0, -24.0, -25.0, -26.0, -28.0, -30.0, -35.0, -40.0]

SPEC = [
    ("NLMS", "adaptive"),
    ("NLMF", "adaptive"),
    ("FAST_NLMF", "adaptive"),
    ("MOMENTUM", "momentum"),
    ("ADAM", "adam"),
]
KEYS = [s[0] for s in SPEC]
TAIL = int(0.9 * N)


def first_cross(db_curve, target):
    hit = db_curve <= target
    if not hit.any():
        return -1
    return int(np.argmax(hit))


def train(kind, key, X, d, W1i, b1i, W2i, b2i):
    if kind == "adaptive":
        return M.train_mlp_bp(X, d, W1i, b1i, W2i, b2i,
                              mu=MU, alpha=M.ALPHA, eps=M.EPS, mode=key)
    return M.train_mlp_plain(X, d, W1i, b1i, W2i, b2i, mu=MU, optimiser=kind)


def dump(res, rows, ens, n_done):
    with open(res / "mu1e3_per_run.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "run", "tail_dB"]
                   + [f"iter_to_{abs(int(t))}dB" for t in TARGETS])
        w.writerows(rows)
    np.savez(res / "mu1e3_curves.npz",
             **{k: ens[k] / n_done for k in KEYS},
             n_done=n_done, N=N, mu=MU)


def main():
    res = HERE / "results"
    res.mkdir(parents=True, exist_ok=True)

    ens = {k: np.zeros(N) for k in KEYS}
    rows = []
    t0 = time.time()

    for mc in range(MONTE):
        rng = np.random.RandomState(mc)
        X, d, W1i, b1i, W2i, b2i = M.make_run(rng, N)

        for key, kind in SPEC:
            mse = train(kind, key, X, d, W1i, b1i, W2i, b2i)
            if not np.all(np.isfinite(mse)):
                print(f"  run {mc}: {key} produced non-finite values", flush=True)
                rows.append([key, mc, "nonfinite"] + [""] * len(TARGETS))
                continue
            ens[key] += mse
            sm = 10 * np.log10(M.moving_average(mse, M.WINDOW) + M.EPS)
            rows.append([key, mc, f"{M.steady_db(mse, TAIL):.6f}"]
                        + [("" if c < 0 else c)
                           for c in (first_cross(sm, t) for t in TARGETS)])

        if (mc + 1) % CHECKPOINT == 0 or mc + 1 == MONTE:
            dump(res, rows, ens, mc + 1)
            el = time.time() - t0
            rate = el / (mc + 1)
            print(f"  run {mc + 1}/{MONTE}  {el:.0f} s  "
                  f"eta {(MONTE - mc - 1) * rate / 60:.0f} min  [checkpointed]",
                  flush=True)

    print("\nEnsemble level over the last 10 % and flatness slope:")
    for key in KEYS:
        e = ens[key] / MONTE
        tail = M.steady_db(e, TAIL)
        slope = tail - M.steady_db(e, int(0.8 * N))
        print(f"  {key:11s} {tail:9.4f} dB   {slope:+8.4f} dB/10k")

    print("\nPer-run tail dB (mean +/- std) and iterations to -22 dB:")
    for key in KEYS:
        tails = np.array([float(r[2]) for r in rows
                          if r[0] == key and r[2] != "nonfinite"])
        c22 = np.array([int(r[4]) for r in rows
                        if r[0] == key and r[2] != "nonfinite" and r[4] != ""])
        line = f"  {key:11s} {tails.mean():9.4f} +/- {tails.std(ddof=1):6.4f}"
        if len(c22):
            line += f"   -22 dB: {c22.mean():8.0f} +/- {c22.std(ddof=1):6.0f} ({len(c22)}/{len(tails)})"
        else:
            line += "   -22 dB: never"
        print(line)

    print("\nSaved:", res / "mu1e3_per_run.csv")
    print("Saved:", res / "mu1e3_curves.npz")


if __name__ == "__main__":
    main()
