"""Per-iteration runtime benchmark for the compared adaptation rules.

Measures the wall-clock cost of one online update for each rule, using the
same update code that produces the paper's figures and tables:

  * linear filter (§5.2)      -- update loops copied verbatim from FastLMS.py
  * one-hidden-layer MLP (§5.3) -- mlp_synth.train_mlp_bp
  * LSTM (§5.4)               -- lstm.train_one_standard_lstm /
                                  lstm.train_one_adaptive_lstm

Everything runs on the CPU in the same NumPy environment as the experiments.
"""
import csv
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for cand in (HERE,):
    if (cand / "mlp_synth.py").exists() and (cand / "lstm.py").exists():
        sys.path.insert(0, str(cand))
        CODE_DIR = cand
        break
else:
    raise SystemExit("mlp_synth.py / lstm.py not found")

import mlp_synth
import lstm

REPEATS = 15
MLP_N = 20000
LSTM_N = 1500
LIN_N = 100000


def frac_power(x, alpha):
    return np.sign(x) * (np.abs(x) ** alpha)


def bench(fn, n_iter, repeats=REPEATS):
    """Per-iteration time in seconds: (best, median, worst) over repeats.

    The best value is the reported figure: for a micro-benchmark the minimum
    over repetitions is the least contaminated estimator, since interference
    from other processes and from frequency scaling can only make a run
    slower. The median and the maximum are kept to expose the spread.
    """
    fn(50)                      # warm-up
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(n_iter)
        samples.append((time.perf_counter() - t0) / n_iter)
    arr = np.array(samples)
    return float(arr.min()), float(np.median(arr)), float(arr.max())


# ---------------------------------------------------------------- linear
def bench_linear():
    L, sigma, eps, mu, alpha = 4, 1e-5, 1e-12, 0.005, 0.5
    rng = np.random.RandomState(0)
    X = rng.randn(LIN_N, L)
    w_true = 2 * rng.randn(L)
    d = X @ w_true + np.sqrt(sigma) * rng.randn(LIN_N)
    w_init = 10 * rng.randn(L)

    def run_nlms(n):
        w = w_init.copy()
        for k in range(n):
            x_n = X[k]
            e_n = d[k] - w @ x_n
            w = w + mu * e_n * x_n / (x_n @ x_n + eps)

    def run_nlmf(n):
        w = w_init.copy()
        for k in range(n):
            x_n = X[k]
            e_n = d[k] - w @ x_n
            s_n = frac_power(x_n, alpha)
            w = w + mu * frac_power(e_n, 2 - alpha) * s_n / (s_n @ s_n + eps)

    def run_fast(n):
        w = w_init.copy()
        for k in range(n):
            x_n = X[k]
            e_n = d[k] - w @ x_n
            beta = 0.5 * (1 + e_n ** 2 / (1 + e_n ** 2))
            s_n = frac_power(x_n, alpha + 1 - beta)
            w = w + mu * frac_power(e_n, 1 + beta - alpha) * s_n / (s_n @ s_n + eps)

    return {'NLMS': bench(run_nlms, LIN_N),
            'NLMF': bench(run_nlmf, LIN_N),
            'Fast NLMF': bench(run_fast, LIN_N)}


# ---------------------------------------------------------------- MLP
def bench_mlp():
    L, H, mu, alpha, eps = 4, 16, 1e-4, 0.95, 1e-6
    rng = np.random.RandomState(0)
    X = rng.randn(MLP_N, L)
    d = rng.randn(MLP_N)
    W1 = 0.2 * rng.randn(H, L)
    b1 = np.zeros(H)
    W2 = 0.2 * rng.randn(H) / np.sqrt(H)
    b2 = 0.0

    out = {}
    for mode, label in (('NLMS', 'NLMS'), ('NLMF', 'NLMF'),
                        ('FAST_NLMF', 'Fast NLMF')):
        out[label] = bench(
            lambda n, mode=mode: mlp_synth.train_mlp_bp(
                X[:n], d[:n], W1, b1, W2, b2, mu, alpha, eps, mode=mode),
            MLP_N)
    return out


# ---------------------------------------------------------------- LSTM
def bench_lstm():
    data = lstm.load_data()
    p = lstm.init_lstm(data["feature_cols"].__len__(), 42)

    # Pre-extract the training sequences so that only the update itself is
    # timed (sample extraction is identical for every rule and would dilute
    # the comparison). Distinct samples are used so that the recurrent state
    # stays in the same regime as in the actual training run.
    starts = list(data["train_starts"])[:LSTM_N]
    samples = [lstm.get_sample(data, int(st)) for st in starts]

    def run_std(n):
        q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
        for x_seq, target in samples[:n]:
            lstm.train_one_standard_lstm(q, x_seq, target)

    def run_adaptive(n, mode):
        q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
        for x_seq, target in samples[:n]:
            lstm.train_one_adaptive_lstm(q, x_seq, target, mode)

    out = {}
    out['Standard LSTM'] = bench(run_std, LSTM_N)
    for mode, label in (('NLMS', 'NLMS'), ('NLMF', 'NLMF'),
                        ('FAST_NLMF', 'Fast NLMF')):
        out[label] = bench(lambda n, mode=mode: run_adaptive(n, mode), LSTM_N)
    return out


def main():
    print('CPU        :', platform.processor() or platform.machine())
    print('platform  :', platform.platform())
    print('python    :', platform.python_version(), '| numpy', np.__version__)
    print()

    families = [('linear filter (Sec. 5.2)', bench_linear()),
                ('one-hidden-layer MLP (Sec. 5.3)', bench_mlp()),
                ('LSTM (Sec. 5.4)', bench_lstm())]

    rows = []
    for fam, res in families:
        print('=== %s ===' % fam)
        base = res.get('NLMS')[0] or res.get('Standard LSTM')[0]
        for k, (best, med, hi) in res.items():
            print('   %-16s best %7.4f ms  [median %7.4f  worst %7.4f]  x%5.2f  (+%6.1f us)'
                  % (k, best * 1e3, med * 1e3, hi * 1e3, best / base,
                     (best - base) * 1e6))
            rows.append({'family': fam, 'method': k,
                         'ms_per_iteration': round(best * 1e3, 4),
                         'median_ms': round(med * 1e3, 4),
                         'max_ms': round(hi * 1e3, 4),
                         'ratio_vs_first_order': round(best / base, 4),
                         'overhead_us': round((best - base) * 1e6, 1)})
        print()

    out_csv = HERE / 'results' / 'runtime_per_iteration.csv'
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['family', 'method',
                                          'ms_per_iteration', 'median_ms',
                                          'max_ms',
                                          'ratio_vs_first_order',
                                          'overhead_us'])
        w.writeheader()
        w.writerows(rows)
    print('Saved:', out_csv)


if __name__ == '__main__':
    main()
