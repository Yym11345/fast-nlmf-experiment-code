"""Alpha sensitivity of the fixed-order and dynamic-order rules.

Feedback item: "Choice of alpha: alpha changes between experiments (0.5,
0.55, 0.95). Please add a short sensitivity test over alpha for at least one
experiment."

Protocol (linear system identification, Section 5.1):
  * N = 100000 samples, same teacher-student setting as FastLMS.py
  * the teacher, the input sequence and the initial weight are drawn once per
    Monte Carlo run and SHARED by every alpha value, so that the comparison
    across alpha values is paired and the data variance does not enter it
  * NLMS does not depend on alpha and is run once as the baseline
  * the whole ensemble curve is stored, so that any metric can be derived
    afterwards without re-running the experiment

Two families of metrics are reported:
  * steady state: ensemble-averaged MSE over the final 10% of the samples
    (the quantity the paper reports elsewhere).  In this task every rule sits
    on the observation-noise floor, so this metric is kept as a control but is
    not the informative one.
  * transient: the iteration at which the smoothed ensemble curve first
    reaches a given error level, and the ensemble error at a fixed iteration.
    This is where the rules differ and where the dynamic order acts.

Usage:
  python alpha_sensitivity.py probe   # MONTE = 20, quick trend check
  python alpha_sensitivity.py full    # MONTE = 500, the reported experiment
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'

L, N, sigma, eps, mu = 4, 100000, 1e-5, 1e-12, 0.005
ALPHAS = [0.3, 0.5, 0.7, 0.85, 0.95, 1.0]
STEADY_FRAC = 0.10
SMOOTH_WIN = 500
THRESHOLDS = [-30.0, -35.0, -40.0, -45.0, -48.0]
FIXED_ITER = 20000


def frac_power(x, a):
    return np.sign(x) * (np.abs(x) ** a)


def moving_average(x, window=SMOOTH_WIN):
    pad = window // 2
    xp = np.pad(x, (pad, window - 1 - pad), mode='edge')
    return np.convolve(xp, np.ones(window) / window, mode='valid')


def run_nlms(X, d, w_init):
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n]
        e = d[n] - w @ x
        w = w + mu * e * x / (x @ x + eps)
        out[n] = e ** 2
    return out


def run_nlmf(X, d, w_init, alpha):
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n]
        e = d[n] - w @ x
        s = frac_power(x, alpha)
        w = w + mu * frac_power(e, 2 - alpha) * s / (s @ s + eps)
        out[n] = e ** 2
    return out


def run_fast(X, d, w_init, alpha):
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n]
        e = d[n] - w @ x
        beta = 0.5 * (1 + e ** 2 / (1 + e ** 2))
        s = frac_power(x, alpha + 1 - beta)
        w = w + mu * frac_power(e, 1 + beta - alpha) * s / (s @ s + eps)
        out[n] = e ** 2
    return out


def crossings(smooth_db):
    """First iteration at which the curve reaches each threshold."""
    out = {}
    for th in THRESHOLDS:
        idx = np.nonzero(smooth_db <= th)[0]
        out[th] = int(idx[0]) if len(idx) else -1
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'probe'
    monte = 20 if mode == 'probe' else 500
    np.random.seed(0)
    print('mode=%s  MONTE=%d  N=%d  alphas=%s  (numpy seed 0)'
          % (mode, monte, N, ALPHAS))

    acc = {}      # rule key -> per-run steady-state dB
    curves = {}   # rule key -> sum of the MSE curves over the runs
    t_start = time.time()

    for mc in range(monte):
        w_true = 2 * np.random.randn(L)
        X = np.random.randn(N, L)
        d = X @ w_true + np.sqrt(sigma) * np.random.randn(N)
        w_init = 10 * np.random.randn(L)

        batch = {'NLMS': run_nlms(X, d, w_init)}
        for a in ALPHAS:
            batch[('NLMF', a)] = run_nlmf(X, d, w_init, a)
            batch[('FAST_NLMF', a)] = run_fast(X, d, w_init, a)

        for key, curve in batch.items():
            tail = curve[int((1 - STEADY_FRAC) * len(curve)):]
            acc.setdefault(key, []).append(10 * np.log10(np.mean(tail) + eps))
            curves.setdefault(key, np.zeros(N))
            curves[key] += curve
        print('  run %d/%d  (%.0f s elapsed)' % (mc + 1, monte, time.time() - t_start), flush=True)

    OUT.mkdir(exist_ok=True)
    npz = OUT / ('alpha_sensitivity_curves_%s.npz' % mode)
    np.savez(npz, **{(k if isinstance(k, str) else '%s_a%.2f' % k): v / monte
                      for k, v in curves.items()})
    print()
    print('Saved:', npz)

    rows = []
    hdr = ('%-14s %6s %10s %8s' % ('rule', 'alpha', 'steady dB', 'std'))
    for th in THRESHOLDS:
        hdr += ' %9s' % ('n@-%.0fdB' % th)
    hdr += ' %11s' % ('dB@-20k')
    print(hdr)

    for key in curves:
        if isinstance(key, str):
            method, a = key, None
        else:
            method, a = key
        ens = curves[key] / monte
        ens_db = 10 * np.log10(ens + eps)
        sm = moving_average(ens_db)
        steady = 10 * np.log10(np.mean(ens[int((1 - STEADY_FRAC) * N):]) + eps)
        cr = crossings(sm)
        row = {'method': method, 'alpha': a,
               'steady_db': round(steady, 4),
               'steady_std_db': round(float(np.std(acc[key], ddof=1)), 4)}
        line = '%-14s %6s %10.3f %8.3f' % (method, ('-' if a is None else '%.2f' % a),
                                            steady, np.std(acc[key], ddof=1))
        for th in THRESHOLDS:
            row['iters_to_%ddB' % int(th)] = cr[th]
            line += ' %9s' % (cr[th] if cr[th] > 0 else 'n/r')
        v = float(ens_db[FIXED_ITER])
        row['db_at_%d' % FIXED_ITER] = round(v, 4)
        line += ' %11.3f' % v
        rows.append(row)
        print(line)

    out_csv = OUT / ('alpha_sensitivity_%s.csv' % mode)
    fields = list(rows[0].keys())
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print()
    print('Saved:', out_csv)
    print('total %.1f min' % ((time.time() - t_start) / 60))


if __name__ == '__main__':
    main()
