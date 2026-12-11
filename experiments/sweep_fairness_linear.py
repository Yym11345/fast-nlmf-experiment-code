"""
sweep_fairness_linear.py

Matched-steady-state comparison for the linear system identification of
Section 5.1.

The data stream is the one of `alpha_sensitivity.py` (np.random.seed(0) and
the same per-run draw order), so the ensemble curves of this run must
reproduce `alpha_sensitivity_curves_full.npz` at NLMS, NLMF alpha = 0.5 and
Fast NLMF alpha = 0.5 bit for bit.  That identity is the acceptance test of
the script.

On top of the ensemble quantities it records the per-run crossing times, so
that the three rules can be compared with paired statistics as in the
one-hidden-layer MLP experiment.

Protocol (Section 5.1): L = 4, N = 100000, teacher weights ~ N(0, 2^2),
observation noise variance 1e-5, filter initialisation ~ N(0, 10^2),
mu = 0.005, alpha = 0.5, eps = 1e-12, 500 Monte Carlo runs.

Usage:
    python sweep_fairness_linear.py --smoke   # 5 runs, plumbing check
    python sweep_fairness_linear.py           # the full 500 runs
"""
import sys
import time
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from falbp import train_linear_falbp

RES = HERE / "results"

L, N, sigma, eps, mu = 4, 100000, 1e-5, 1e-12, 0.005
alpha = 0.5
WINDOW = 500
TARGETS = [30, 35, 40, 45, 48]
RULES = ["NLMS", "NLMF", "FAST_NLMF"]

# the Case-4 fractional rule of [33], with its own step size; None until the
# scan of scan_falbp_mu.py has selected the value that matches the level of
# the three adaptive rules
FALBP_ALPHA = 0.95     # best non-degenerate order; alpha = 1 degenerates to NLMS
FALBP_MU = 0.005       # the protocol step size, at which all four rules share the level

if FALBP_MU is not None:
    RULES = RULES + ["FALBP"]

SMOKE = "--smoke" in sys.argv
MONTE = 5 if SMOKE else 500
SUFFIX = "_smoke" if SMOKE else ""


def frac_power(x, a):
    return np.sign(x) * (np.abs(x) ** a)


def moving_average(x, window=WINDOW):
    pad = window // 2
    xp = np.pad(x, (pad, window - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(window) / window, mode="valid")


def run_nlms(X, d, w_init, mu):
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        e = d[n] - w @ x
        w = w + mu * e * x / (x @ x + eps)
        out[n] = e ** 2
    return out


def run_nlmf(X, d, w_init, mu, alpha):
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        e = d[n] - w @ x
        s = frac_power(x, alpha)
        w = w + mu * frac_power(e, 2 - alpha) * s / (s @ s + eps)
        out[n] = e ** 2
    return out


def run_fast(X, d, w_init, mu, alpha):
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        e = d[n] - w @ x
        beta = 0.5 * (1 + e ** 2 / (1 + e ** 2))
        s = frac_power(x, alpha + 1 - beta)
        w = w + mu * frac_power(e, 1 + beta - alpha) * s / (s @ s + eps)
        out[n] = e ** 2
    return out


RUNNERS = {"NLMS": run_nlms, "NLMF": run_nlmf, "FAST_NLMF": run_fast}

# every rule carries its own step size; the values of the three adaptive
# rules are the ones of the published protocol unless MU_BY_RULE says
# otherwise
MU_BY_RULE = {"NLMS": mu, "NLMF": mu, "FAST_NLMF": mu}


def first_cross(sm, th):
    hit = sm <= -float(th)
    return int(np.argmax(hit)) if hit.any() else -1


def dump(per_run_rows, curves, done):
    RES.mkdir(parents=True, exist_ok=True)
    fields = ["rule", "run", "tail_dB"] + ["iter_to_%ddB" % t for t in TARGETS]
    with open(RES / ("fairness_linear_per_run%s.csv" % SUFFIX), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_run_rows)
    np.savez(RES / ("fairness_linear_curves%s.npz" % SUFFIX),
             **{k: v / done for k, v in curves.items()})


def main():
    np.random.seed(0)
    print("MONTE=%d  N=%d  mu=%g  alpha=%g  (numpy seed 0)" % (MONTE, N, mu, alpha))

    per_run_rows = []
    curves = {}
    t0 = time.time()
    for mc in range(MONTE):
        w_true = 2 * np.random.randn(L)
        X = np.random.randn(N, L)
        d = X @ w_true + np.sqrt(sigma) * np.random.randn(N)
        w_init = 10 * np.random.randn(L)

        for r in RULES:
            if r == "FALBP":
                curve = train_linear_falbp(X, d, w_init, mu=FALBP_MU,
                                           alpha=FALBP_ALPHA, eps=eps)
            else:
                m = MU_BY_RULE[r]
                curve = (run_nlms(X, d, w_init, m) if r == "NLMS"
                         else RUNNERS[r](X, d, w_init, m, alpha))
            tail = curve[int(0.9 * N):]
            sm = moving_average(10 * np.log10(curve + eps))
            rec = {"rule": r, "run": mc,
                   "tail_dB": 10 * np.log10(np.mean(tail) + eps)}
            for t in TARGETS:
                rec["iter_to_%ddB" % t] = first_cross(sm, t)
            per_run_rows.append(rec)
            curves[r] = curves.get(r, np.zeros(N)) + curve

        if (mc + 1) % 25 == 0 or mc + 1 == MONTE:
            dump(per_run_rows, curves, mc + 1)
            print("  run %d/%d  (%.0f s elapsed)" % (mc + 1, MONTE, time.time() - t0),
                  flush=True)

    # ---- acceptance test against the published alpha sweep ----
    ref = np.load(RES / "alpha_sensitivity_curves_full.npz")
    print()
    print("acceptance against alpha_sensitivity_curves_full.npz:")
    for r, key in (("NLMS", "NLMS"), ("NLMF", "NLMF_a0.50"),
                   ("FAST_NLMF", "FAST_NLMF_a0.50")):
        mine = curves[r] / MONTE
        if MONTE != 500:
            print("  %-11s (skipped, not the full 500 runs)" % r)
            continue
        diff = np.max(np.abs(mine - ref[key]))
        print("  %-11s max |difference| = %.3e  %s"
              % (r, diff, "MATCH" if diff < 1e-12 else "MISMATCH"))

    # ---- the table ----
    print()
    print("  %-11s %-9s %9s %8s %s" % ("rule", "mu", "level dB", "slope",
                                        "  ".join("@-%d dB" % t for t in TARGETS)))
    table = {}
    for r in RULES:
        ens = curves[r] / MONTE
        tail = 10 * np.log10(np.mean(ens[int(0.9 * N):]) + eps)
        prev = 10 * np.log10(np.mean(ens[int(0.8 * N):int(0.9 * N)]) + eps)
        sm = moving_average(10 * np.log10(ens + eps))
        cr = [first_cross(sm, t) for t in TARGETS]
        table[r] = (tail, tail - prev, cr)
        mu_used = FALBP_MU if r == "FALBP" else MU_BY_RULE[r]
        print("  %-11s %-9g %9.4f %+8.4f %s"
              % (r, mu_used, tail, tail - prev, "  ".join("%9d" % c for c in cr)))

    print()
    print("paired per-run comparison, iterations to -45 dB:")
    key45 = "iter_to_45dB"
    per = {r: {int(x["run"]): x for x in per_run_rows if x["rule"] == r}
           for r in RULES}
    for a, b in (("FAST_NLMF", "NLMS"), ("FAST_NLMF", "NLMF")):
        runs = sorted(set(per[a]) & set(per[b]))
        diff = np.array([per[a][r][key45] - per[b][r][key45]
                         for r in runs], dtype=float)
        missing = any(per[a][r][key45] < 0 or per[b][r][key45] < 0 for r in runs)
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        ratio = np.array([per[a][r][key45] / per[b][r][key45]
                          for r in runs], dtype=float)
        print("  %-11s vs %-11s  diff %9.0f +/- %7.0f  t=%6.2f  faster in %d/%d"
              "  median ratio %.2f%s"
              % (a, b, diff.mean(), diff.std(ddof=1), t,
                 int((diff < 0).sum()), len(diff), np.median(ratio),
                 "  (some runs never reached -45 dB)" if missing else ""))

    print()
    print("paired per-run comparison, steady-state level:")
    for a, b in (("FAST_NLMF", "NLMS"), ("FAST_NLMF", "NLMF")):
        runs = sorted(set(per[a]) & set(per[b]))
        diff = np.array([per[a][r]["tail_dB"] - per[b][r]["tail_dB"]
                         for r in runs], dtype=float)
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        print("  %-11s vs %-11s  diff %+7.3f +/- %6.3f  t=%6.2f  lower in %d/%d"
              % (a, b, diff.mean(), diff.std(ddof=1), t, int((diff < 0).sum()), len(diff)))


if __name__ == "__main__":
    main()
