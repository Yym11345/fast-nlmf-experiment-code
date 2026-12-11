"""
mlp_real_baselines.py

SGD with momentum and Adam added to the real ETTh1 one-step-ahead MLP
experiment of Section 5.4, under the identical protocol of `mlp_real.py`.

The three adaptive rules keep the step size of that experiment; momentum and
Adam are first-order methods with their own natural scale and cannot reuse
it, so each of them is given its own step size, selected by the scan
(`--scan`) under a shortened budget.

Protocol (identical to mlp_real.py): L = 4, H = 16, tanh, weight
initialisation N(0, 0.2^2) and zero biases, alpha = 0.95 for the two
fractional rules, eps = 1e-6, the ETTh1 oil-temperature channel with the
standardisation estimated on the first 70 % of the records, one online pass
in chronological order, 500 Monte Carlo runs that differ only in the weight
initialisation.  The steady state is the MSE over the final 10 % of the
sequence.

Usage:
    python mlp_real_baselines.py --scan    # step-size scan, shortened budget
    python mlp_real_baselines.py            # full run, 500 Monte Carlo runs
"""
import sys
import time
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mlp_real import load_etth1_ot, train_mlp_bp
from mlp_synth_baselines import train_mlp_plain

L, H = 4, 16
ALPHA = 0.95
EPS = 1e-6
MU_ADAPTIVE = 1e-4
MU_MOMENTUM = 1e-3        # from the scan: best steady level on ETTh1
MU_ADAM = 3e-4           # from the scan: best steady level on ETTh1
WINDOW = 1000
PREFIX_FRAC = 0.7      # fraction of the sequence used to select a step size

SMOKE = "--smoke" in sys.argv
SCAN = "--scan" in sys.argv
SCAN_FULL = "--scan-full" in sys.argv
SUFFIX = "_smoke" if SMOKE else ("_scan" if SCAN else ("_scanfull" if SCAN_FULL else ""))

MONTE = 3 if SMOKE else (20 if (SCAN or SCAN_FULL) else 500)
SCAN_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
SCAN_REF = -20.0          # the reference level used for the speed criterion

RES = HERE / "results"


def moving_average(x, window=WINDOW):
    pad = window // 2
    xp = np.pad(x, (pad, window - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(window) / window, mode="valid")


def run_adaptive(mode, X, d, init, mu):
    W1, b1, W2, b2 = init
    return train_mlp_bp(X, d, W1, b1, W2, b2, mu, ALPHA, EPS, mode=mode)


def run_plain(optimiser, X, d, init, mu):
    W1, b1, W2, b2 = init
    return train_mlp_plain(X, d, W1, b1, W2, b2, mu, optimiser=optimiser)


def main():
    np.random.seed(0)
    X, d = load_etth1_ot(L)
    N = X.shape[0]
    steady_start = int(0.9 * N)

    if SCAN or SCAN_FULL:
        print("scan: MONTE=%d N=%d" % (MONTE, N))
        rows = []
        # The reported quantity of this experiment is the MSE over the final
        # 10 % of the sequence, so a step size selected on that quantity would
        # be selected on the data it is evaluated on.  The default scan
        # therefore runs the pass over the first PREFIX of the sequence and
        # measures the level over the final 10 % of that prefix, which leaves
        # the reported segment untouched; --scan-full repeats the scan on the
        # whole sequence, which is the criterion that would not be allowed.
        if SCAN_FULL:
            n_prefix = N
        else:
            n_prefix = int(PREFIX_FRAC * N)
        Xp, dp = X[:n_prefix], d[:n_prefix]
        tail_p = int(0.9 * n_prefix)
        print("  selection segment: %d of %d samples (%.0f %%)"
              % (n_prefix, N, 100.0 * n_prefix / N))

        def scan_one(name, kind, mu):
            acc = np.zeros(n_prefix)
            cross = []
            bad = 0
            for mc in range(MONTE):
                init = (0.2 * np.random.randn(H, L), np.zeros(H),
                        0.2 * np.random.randn(H) / np.sqrt(H), 0.0)
                c = None
                try:
                    c = (run_plain(name, Xp, dp, init, mu) if kind == "plain"
                         else run_adaptive(name, Xp, dp, init, mu))
                except (OverflowError, FloatingPointError, ValueError):
                    bad += 1
                    continue
                if not np.all(np.isfinite(c)):
                    bad += 1
                    continue
                acc += c
                sm = 10 * np.log10(moving_average(c) + EPS)
                hit = sm <= SCAN_REF
                cross.append(int(np.argmax(hit)) if hit.any() else -1)
            if bad:
                rows.append((name, mu, float("nan"), -1, bad))
                print("  %-9s mu=%-8g DIVERGED in %d/%d runs"
                      % (name, mu, bad, MONTE), flush=True)
                return
            v = 10 * np.log10(np.mean(acc[tail_p:]) / MONTE + EPS)
            good = [c for c in cross if c >= 0]
            t = int(np.median(good)) if good else -1
            rows.append((name, mu, v, t, 0))
            print("  %-9s mu=%-8g steady %8.4f dB   to %g dB: %s"
                  % (name, mu, v, -SCAN_REF,
                     "never" if t < 0 else "%d" % t), flush=True)

        for opt in ("momentum", "adam"):
            for mu in SCAN_GRID:
                scan_one(opt, "plain", mu)
        for mode in ("NLMS", "NLMF", "FAST_NLMF"):
            for mu in SCAN_GRID:
                scan_one(mode, "adaptive", mu)

        with open(RES / ("mlp_real_baselines%s.csv" % SUFFIX), "w",
                  newline="") as f:
            w = csv.writer(f)
            w.writerow(["optimiser", "mu", "steady_dB",
                        "iters_to_%ddB" % int(-SCAN_REF), "n_diverged"])
            for r in rows:
                w.writerow([r[0], r[1], ("diverged" if not np.isfinite(r[2])
                                         else "%.4f" % r[2]), r[3], r[4]])
        print("Saved:", RES / ("mlp_real_baselines%s.csv" % SUFFIX))
        return

    rules = [("NLMS", "adaptive", MU_ADAPTIVE), ("NLMF", "adaptive", MU_ADAPTIVE),
             ("FAST_NLMF", "adaptive", MU_ADAPTIVE),
             ("MOMENTUM", "plain", MU_MOMENTUM), ("ADAM", "plain", MU_ADAM)]

    ens = {r: np.zeros(N) for r, _, _ in rules}
    per_run = {r: [] for r, _, _ in rules}
    t0 = time.time()
    for mc in range(MONTE):
        init = (0.2 * np.random.randn(H, L), np.zeros(H),
                0.2 * np.random.randn(H) / np.sqrt(H), 0.0)
        for r, kind, mu in rules:
            if kind == "adaptive":
                c = run_adaptive(r, X, d, init, mu)
            else:
                c = run_plain(r.lower(), X, d, init, mu)
            if not np.all(np.isfinite(c)):
                per_run[r].append(float("nan"))
                continue
            ens[r] += c
            per_run[r].append(10 * np.log10(np.mean(c[steady_start:]) + EPS))
        if (mc + 1) % 25 == 0 or mc + 1 == MONTE:
            print("  run %d/%d (%.0f s)" % (mc + 1, MONTE, time.time() - t0),
                  flush=True)

    print()
    print("  %-11s %-9s %12s %12s" % ("rule", "mu", "ensemble dB", "per-run mean+-std"))
    for r, kind, mu in rules:
        v = 10 * np.log10(np.mean(ens[r][steady_start:]) / MONTE + EPS)
        a = np.array(per_run[r], dtype=float)
        a = a[np.isfinite(a)]
        print("  %-11s %-9g %12.4f %8.4f +- %.4f"
              % (r, mu, v, a.mean(), a.std(ddof=1)))

    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / ("mlp_real_baselines%s.csv" % SUFFIX), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "mu", "ensemble_steady_dB", "per_run_mean_dB",
                    "per_run_std_dB", "n_runs", "N"])
        for r, kind, mu in rules:
            v = 10 * np.log10(np.mean(ens[r][steady_start:]) / MONTE + EPS)
            a = np.array(per_run[r], dtype=float)
            a = a[np.isfinite(a)]
            w.writerow([r, mu, "%.4f" % v, "%.4f" % a.mean(),
                        "%.4f" % a.std(ddof=1), len(a), N])
    print("Saved:", RES / ("mlp_real_baselines%s.csv" % SUFFIX))

    # ---- the ensemble curves, so that the figure can be redrawn without
    # ---- repeating the 500 runs
    np.savez(RES / ("mlp_real_baselines_curves%s.npz" % SUFFIX),
             **{r: ens[r] / MONTE for r, _, _ in rules},
             **{("%s_mu" % r): np.array([mu]) for r, _, mu in rules})
    print("Saved:", RES / ("mlp_real_baselines_curves%s.npz" % SUFFIX))

    # ---- figure ----
    styles = {"NLMS": ("b", "-", "MLP-NLMS-BP"),
              "NLMF": ("g", "-", "MLP-NLMF-BP"),
              "FAST_NLMF": ("r", "-", "MLP-Fast NLMF-BP"),
              "MOMENTUM": ("m", "--", "MLP-Momentum"),
              "ADAM": ("c", "--", "MLP-Adam")}
    plt.figure(figsize=(7.5, 4.5))
    for r, kind, mu in rules:
        c, ls, lab = styles[r]
        sm = 10 * np.log10(moving_average(ens[r] / MONTE) + EPS)
        plt.plot(sm, color=c, linestyle=ls, linewidth=1.8, label=lab)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Smoothed MSE / dB", fontsize=12)
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    plt.legend(fontsize=10, loc="upper right")
    plt.tick_params(labelsize=10)
    plt.tight_layout()
    fig_dir = HERE.parent / "Programmes"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_png = fig_dir / ("mlp_real_baselines%s.png" % SUFFIX)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
