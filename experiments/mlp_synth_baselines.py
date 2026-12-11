"""
mlp_synth_baselines.py

Momentum (heavy-ball) and Adam baselines for the one-hidden-layer MLP
teacher-student experiment of Section 5.3, requested by the co-author:

    "Baselines: please add SGD with momentum and Adam, plus at least one of the
     fractional-order methods we cite ([33]-[36])."

The three adaptive rules (NLMS / NLMF / Fast NLMF) are re-run here under the
*identical* protocol of `mlp_synth.py`, so that the five rules are compared on
the same data, the same initialisation and the same budget.  Reproducing the
three steady-state values of Section 5.3 (NLMS -24.2583, NLMF -24.0579,
Fast NLMF -24.0573 dB) is the acceptance test of this script.

Protocol (must not diverge from mlp_synth.py):
    L = 4 inputs, H = 16 hidden units, tanh activation, linear output neuron
    teacher weights ~ N(0, 0.5^2), output weight divided by sqrt(H), biases 0
    student weights ~ N(0, 0.2^2), biases 0
    N = 100000 samples per run, 300 Monte Carlo runs, noise variance 1e-5
    the three adaptive rules share mu = 1e-4; fractional rules use alpha = 0.95
    eps (normalisation denominator) = 1e-6

Step sizes: momentum and Adam have their own natural scale and cannot reuse
mu = 1e-4, so each gets its own mu, selected by a scan under a shortened
budget (`--scan`).  The article must state this explicitly.

Usage:
    python mlp_synth_baselines.py --scan    # mu scan, shortened budget
    python mlp_synth_baselines.py           # full run, 300 Monte Carlo runs
    python mlp_synth_baselines.py --smoke   # tiny budget, plumbing check only
"""
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from falbp import train_mlp_falbp

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent / "Programmes"
RES_DIR = HERE / "results"

SMOKE = "--smoke" in sys.argv
SCAN = "--scan" in sys.argv
SUFFIX = "_smoke" if SMOKE else ("_scan" if SCAN else "")

# ---- protocol (identical to mlp_synth.py) ----
L, H = 4, 16
SIGMA = 1e-5
EPS = 1e-6
W_TRUE_SCALE = 0.5
W_INIT_SCALE = 0.2
WINDOW = 500

MU_ADAPTIVE = 1e-4          # shared by the three adaptive rules
ALPHA = 0.95

BETA_M = 0.9                # momentum
BETA1, BETA2, EPS_A = 0.9, 0.999, 1e-8   # Adam

# Candidate step sizes for the two new baselines.  A coarse probe showed that
# momentum diverges at mu = 1e-1 and that Adam's optimum lies near 3e-4, so the
# grids are centred on those regions rather than on the mu = 1e-4 of the
# adaptive rules.
MU_MOMENTUM_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
MU_ADAM_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

ADAPTIVE_MODES = ["NLMS", "NLMF", "FAST_NLMF"]


def frac_power(x, a):
    return np.sign(x) * (np.abs(x) ** a)


def tanh_activation(u):
    return np.tanh(u)


def tanh_derivative(u):
    return 1 - np.tanh(u) ** 2


def moving_average(x, window_size=500):
    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left
    x_pad = np.pad(x, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window_size) / window_size
    return np.convolve(x_pad, kernel, mode="valid")


# ---------------------------------------------------------------- adaptive
def train_mlp_bp(X, d, W1_init, b1_init, W2_init, b2_init,
                 mu, alpha, eps, mode="NLMS"):
    """The three adaptive rules, verbatim from mlp_synth.py."""
    N = X.shape[0]

    W1 = W1_init.copy()
    b1 = b1_init.copy()
    W2 = W2_init.copy()
    b2 = float(b2_init)

    mse = np.zeros(N)

    for n in range(N):
        x = X[n, :]

        v1 = W1 @ x + b1
        h = tanh_activation(v1)
        y = W2 @ h + b2

        e = d[n] - y

        if mode == "NLMS":
            delta2 = e
            delta1 = (W2 * delta2) * tanh_derivative(v1)
            s_h = h
            s_x = x

        elif mode == "NLMF":
            delta2 = frac_power(e, 2 - alpha)
            delta1 = (frac_power(W2, alpha) * delta2) * tanh_derivative(v1) ** alpha
            s_h = frac_power(h, alpha)
            s_x = frac_power(x, alpha)

        elif mode == "FAST_NLMF":
            beta = 0.5 * (1 + e ** 2 / (1 + e ** 2))
            alpha_x = alpha + 1 - beta
            alpha_e = 1 + beta - alpha
            delta2 = frac_power(e, alpha_e)
            delta1 = (frac_power(W2, alpha_x) * delta2) * tanh_derivative(v1) ** alpha_x
            s_h = frac_power(h, alpha_x)
            s_x = frac_power(x, alpha_x)

        else:
            raise ValueError("Unsupported mode.")

        norm_h = s_h @ s_h + eps
        norm_x = s_x @ s_x + eps

        W2 = W2 + mu * delta2 * s_h / norm_h
        b2 = b2 + mu * delta2

        W1 = W1 + mu * np.outer(delta1, s_x) / norm_x
        b1 = b1 + mu * delta1

        mse[n] = 0.5 * e ** 2

    return mse


# ---------------------------------------------------------------- baselines
def train_mlp_plain(X, d, W1_init, b1_init, W2_init, b2_init,
                    mu, optimiser="momentum"):
    """SGD with momentum (heavy ball) and Adam.

    Both use the ordinary first-order gradient of J = 1/2 e^2, which in the
    notation of train_mlp_bp is

        g_W2 = -outer(delta2, h)      g_b2 = -delta2
        g_W1 = -outer(delta1, x)      g_b1 = -delta1

    with delta2 = e and delta1 = (W2 * e) * tanh'(v1) -- i.e. the NLMS-mode
    deltas, but WITHOUT the per-layer energy normalisation, since momentum and
    Adam are not normalised rules.

    The optimiser state is carried across samples and reset at the start of
    every Monte Carlo run.  `t` restarts from 1 in every run; the bias
    correction of Adam must not be dropped, otherwise the first few dozen steps
    are systematically under-scaled.
    """
    N = X.shape[0]

    W1 = W1_init.copy()
    b1 = b1_init.copy()
    W2 = W2_init.copy()
    b2 = float(b2_init)

    mse = np.zeros(N)

    if optimiser == "momentum":
        vW1 = np.zeros_like(W1)
        vb1 = np.zeros_like(b1)
        vW2 = np.zeros_like(W2)
        vb2 = 0.0
    elif optimiser == "adam":
        mW1 = np.zeros_like(W1)
        vW1 = np.zeros_like(W1)
        mb1 = np.zeros_like(b1)
        vb1 = np.zeros_like(b1)
        mW2 = np.zeros_like(W2)
        vW2 = np.zeros_like(W2)
        mb2 = 0.0
        vb2 = 0.0
    else:
        raise ValueError("Unsupported optimiser.")

    for n in range(N):
        x = X[n, :]

        v1 = W1 @ x + b1
        h = tanh_activation(v1)
        y = W2 @ h + b2

        e = d[n] - y

        # ordinary first-order gradient of J = 1/2 e^2
        delta2 = float(e)
        delta1 = (W2 * delta2) * tanh_derivative(v1)

        # np.outer on a 0-d scalar broadcasts to (1,1) and would silently turn
        # W2 from (H,) into (1,H); build the outer products explicitly.
        gW2 = -delta2 * h
        gb2 = -delta2
        gW1 = -np.outer(delta1, x)
        gb1 = -delta1

        if optimiser == "momentum":
            vW2 = BETA_M * vW2 + gW2
            vb2 = BETA_M * vb2 + gb2
            vW1 = BETA_M * vW1 + gW1
            vb1 = BETA_M * vb1 + gb1

            W2 = W2 - mu * vW2
            b2 = b2 - mu * vb2
            W1 = W1 - mu * vW1
            b1 = b1 - mu * vb1

        else:  # adam
            t = n + 1          # global sample counter within this run
            mW2 = BETA1 * mW2 + (1 - BETA1) * gW2
            vW2 = BETA2 * vW2 + (1 - BETA2) * (gW2 ** 2)
            mW1 = BETA1 * mW1 + (1 - BETA1) * gW1
            vW1 = BETA2 * vW1 + (1 - BETA2) * (gW1 ** 2)
            mb2 = BETA1 * mb2 + (1 - BETA1) * gb2
            vb2 = BETA2 * vb2 + (1 - BETA2) * (gb2 ** 2)
            mb1 = BETA1 * mb1 + (1 - BETA1) * gb1
            vb1 = BETA2 * vb1 + (1 - BETA2) * (gb1 ** 2)

            c1 = 1 - BETA1 ** t
            c2 = 1 - BETA2 ** t
            W2 = W2 - mu * (mW2 / c1) / (np.sqrt(vW2 / c2) + EPS_A)
            b2 = b2 - mu * float(mb2 / c1) / (float(np.sqrt(vb2 / c2)) + EPS_A)
            W1 = W1 - mu * (mW1 / c1) / (np.sqrt(vW1 / c2) + EPS_A)
            b1 = b1 - mu * (mb1 / c1) / (np.sqrt(vb1 / c2) + EPS_A)

        mse[n] = 0.5 * float(e) ** 2

    return mse


# ---------------------------------------------------------------- driver
def make_run(rng, N):
    """Draw one Monte Carlo run.

    `rng` must be the global numpy RNG seeded once with np.random.seed(0), so
    that the sequence of draws is bit-identical to mlp_synth.py: the acceptance
    test of this script is to reproduce the Section 5.3 steady-state values to
    within 0.01 dB, which only holds if the data stream is the same.
    """
    X = rng.randn(N, L)
    noise = np.sqrt(SIGMA) * rng.randn(N)

    W1_true = W_TRUE_SCALE * rng.randn(H, L)
    b1_true = W_TRUE_SCALE * rng.randn(H)
    W2_true = W_TRUE_SCALE * rng.randn(H) / np.sqrt(H)
    b2_true = 0.0

    h_true = tanh_activation(X @ W1_true.T + b1_true)
    d = h_true @ W2_true + b2_true + noise

    W1_init = W_INIT_SCALE * rng.randn(H, L)
    b1_init = np.zeros(H)
    W2_init = W_INIT_SCALE * rng.randn(H) / np.sqrt(H)
    b2_init = 0.0

    return X, d, W1_init, b1_init, W2_init, b2_init


def steady_db(mse, steady_start):
    return 10 * np.log10(np.mean(mse[steady_start:]) + EPS)


def run_ensemble(monte, N, mu_momentum, mu_adam, mu_falbp=None, verbose=True):
    """One ensemble pass over the rules.  Returns curves and per-run steady.

    With mu_falbp given, the Case-4 fractional rule of reference [33] joins
    the comparison with its own step size; otherwise the five original rules
    are run exactly as before.
    """
    keys = ADAPTIVE_MODES + ["MOMENTUM", "ADAM"]
    if mu_falbp is not None:
        keys = keys + ["FALBP"]
    curves = {k: np.zeros(N) for k in keys}
    per_run = {k: np.zeros(monte) for k in keys}
    steady_start = int(0.9 * N)

    # One global stream, exactly as mlp_synth.py does it.
    np.random.seed(0)

    t0 = time.time()
    diverged = {k: [] for k in keys}
    for mc in range(monte):
        X, d, W1i, b1i, W2i, b2i = make_run(np.random, N)

        for m in ADAPTIVE_MODES:
            r = train_mlp_bp(X, d, W1i, b1i, W2i, b2i,
                             mu=MU_ADAPTIVE, alpha=ALPHA, eps=EPS, mode=m)
            curves[m] += r
            per_run[m][mc] = steady_db(r, steady_start)

        for key, mu_val, opt in (("MOMENTUM", mu_momentum, "momentum"),
                                 ("ADAM", mu_adam, "adam")):
            # A step size close to the divergence boundary can blow up on an
            # individual data realisation while the ensemble stays finite.
            # Such a run is recorded, not silently dropped and not allowed to
            # abort the experiment: the divergence rate is itself a result.
            try:
                r = train_mlp_plain(X, d, W1i, b1i, W2i, b2i,
                                    mu=mu_val, optimiser=opt)
                v = steady_db(r, steady_start)
                if not np.isfinite(v) or not np.all(np.isfinite(r)):
                    raise FloatingPointError("non-finite trajectory")
                curves[key] += r
                per_run[key][mc] = v
            except (OverflowError, FloatingPointError, ValueError):
                diverged[key].append(mc)
                per_run[key][mc] = np.nan

        if mu_falbp is not None:
            try:
                r = train_mlp_falbp(X, d, W1i, b1i, W2i, b2i,
                                    mu=mu_falbp, alpha=ALPHA, eps=EPS)
                v = steady_db(r, steady_start)
                if not np.isfinite(v) or not np.all(np.isfinite(r)):
                    raise FloatingPointError("non-finite trajectory")
                curves["FALBP"] += r
                per_run["FALBP"][mc] = v
            except (OverflowError, FloatingPointError, ValueError):
                diverged["FALBP"].append(mc)
                per_run["FALBP"][mc] = np.nan

        if verbose and (mc + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  run {mc + 1}/{monte}  ({el:.0f} s elapsed)", flush=True)

    for k in keys:
        if diverged[k]:
            print(f"  WARNING {k}: {len(diverged[k])}/{monte} runs diverged "
                  f"(first: run {diverged[k][0]})", flush=True)
        # average over the finite runs only
        good = ~np.isnan(per_run[k])
        curves[k] /= max(int(good.sum()), 1)
        assert np.all(np.isfinite(curves[k])), f"{k} contains NaN/Inf!"

    return curves, per_run, steady_start, diverged


def main():
    if SMOKE:
        monte, N = 3, 2000
    elif SCAN:
        monte, N = 20, 100000
    else:
        monte, N = 300, 100000

    if SCAN:
        print("=== mu scan for momentum and Adam (shortened budget) ===")
        print(f"monte={monte}, N={N}")
        scan_rows = []
        for opt, grid in (("momentum", MU_MOMENTUM_GRID), ("adam", MU_ADAM_GRID)):
            for mu in grid:
                ss = int(0.9 * N)
                acc = np.zeros(N)
                diverged = False
                try:
                    np.random.seed(0)
                    for mc in range(monte):
                        X, d, W1i, b1i, W2i, b2i = make_run(np.random, N)
                        acc += train_mlp_plain(X, d, W1i, b1i, W2i, b2i,
                                               mu=mu, optimiser=opt)
                    acc /= monte
                    v = steady_db(acc, ss)
                    if not np.isfinite(v) or not np.all(np.isfinite(acc)):
                        diverged = True
                except (OverflowError, FloatingPointError, ValueError):
                    diverged = True

                if diverged:
                    scan_rows.append((opt, mu, float("nan")))
                    print(f"  {opt:9s} mu={mu:<8g} DIVERGED", flush=True)
                else:
                    scan_rows.append((opt, mu, v))
                    print(f"  {opt:9s} mu={mu:<8g} steady {v:8.4f} dB", flush=True)

        RES_DIR.mkdir(parents=True, exist_ok=True)
        import csv as _csv
        with open(RES_DIR / "mlp_synth_baselines_mu_scan.csv", "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["optimiser", "mu", "ensemble_steady_dB", "monte", "N"])
            for opt, mu, v in scan_rows:
                w.writerow([opt, mu, "diverged" if not np.isfinite(v) else f"{v:.4f}",
                            monte, N])
        print("Saved:", RES_DIR / "mlp_synth_baselines_mu_scan.csv")
        return

    # ---- full / smoke run ----
    mu_momentum = float(sys.argv[sys.argv.index("--mu-momentum") + 1]) \
        if "--mu-momentum" in sys.argv else 1e-2
    mu_adam = float(sys.argv[sys.argv.index("--mu-adam") + 1]) \
        if "--mu-adam" in sys.argv else 1e-2
    mu_falbp = float(sys.argv[sys.argv.index("--mu-falbp") + 1]) \
        if "--mu-falbp" in sys.argv else None

    print(f"monte={monte}, N={N}")
    print(f"mu: adaptive={MU_ADAPTIVE:g}  momentum={mu_momentum:g}  adam={mu_adam:g}"
          + ("" if mu_falbp is None else f"  falbp={mu_falbp:g}"))

    curves, per_run, steady_start, diverged = run_ensemble(
        monte, N, mu_momentum, mu_adam, mu_falbp)

    labels = {
        "NLMS": ("b", "-", "MLP-NLMS-BP"),
        "NLMF": ("g", "-", "MLP-NLMF-BP"),
        "FAST_NLMF": ("r", "-", "MLP-Fast NLMF-BP"),
        "MOMENTUM": ("m", "--", "MLP-Momentum"),
        "ADAM": ("c", "--", "MLP-Adam"),
    }
    if mu_falbp is not None:
        labels["FALBP"] = ("y", ":", "MLP-FAL-BP")

    plt.figure(figsize=(7.5, 4.5))
    for k in labels:
        c, ls, lab = labels[k]
        sm = 10 * np.log10(moving_average(curves[k], WINDOW) + EPS)
        plt.plot(sm, color=c, linestyle=ls, linewidth=1.6, label=lab)
    plt.xlabel("Iteration")
    plt.ylabel("Smoothed MSE / dB")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"mlp_synth_baselines{SUFFIX}.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print("Saved:", out_png)

    print("\nSteady-state MSE (last 10%):")
    ensemble = {}
    for k in labels:
        ndiv = len(diverged[k])
        good = ~np.isnan(per_run[k])
        if good.sum() == 0:
            # every run diverged: the accumulated curve is all zeros and
            # 10*log10(0+eps) would report a meaningless -60 dB.
            ensemble[k] = float("nan")
            print(f"  {labels[k][2]:20s}: all {monte} runs diverged -- no value")
            continue
        v = steady_db(curves[k], steady_start)
        ensemble[k] = v
        note = f"   ({ndiv}/{monte} runs diverged, excluded)" if ndiv else ""
        print(f"  {labels[k][2]:20s}: {v:.4f} dB{note}")

    # ---- dump ----
    RES_DIR.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    with open(RES_DIR / f"mlp_synth_baselines{SUFFIX}.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["mode", "legend", "ensemble_steady_dB", "per_run_mean_dB",
                    "per_run_std_dB", "n_runs", "n_diverged", "N", "mu"])
        for k in labels:
            mu_used = MU_ADAPTIVE if k in ADAPTIVE_MODES else \
                (mu_momentum if k == "MOMENTUM"
                 else mu_adam if k == "ADAM" else mu_falbp)
            good = per_run[k][~np.isnan(per_run[k])]
            w.writerow([k, labels[k][2],
                        "all_diverged" if not np.isfinite(ensemble[k])
                        else f"{ensemble[k]:.4f}",
                        f"{good.mean():.4f}" if len(good) else "nan",
                        f"{good.std(ddof=1):.4f}" if len(good) > 1 else "nan",
                        monte, len(diverged[k]), N, f"{mu_used:g}"])
    print("Saved:", RES_DIR / f"mlp_synth_baselines{SUFFIX}.csv")

    with open(RES_DIR / f"mlp_synth_baselines_per_run{SUFFIX}.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["mode", "run", "steady_dB", "diverged"])
        for k in labels:
            for mc in range(monte):
                v = per_run[k][mc]
                w.writerow([k, mc,
                            "diverged" if np.isnan(v) else f"{v:.6f}",
                            int(np.isnan(v))])
    print("Saved:", RES_DIR / f"mlp_synth_baselines_per_run{SUFFIX}.csv")

    np.savez(RES_DIR / f"mlp_synth_baselines_curves{SUFFIX}.npz", **curves)
    print("Saved:", RES_DIR / f"mlp_synth_baselines_curves{SUFFIX}.npz")


if __name__ == "__main__":
    main()
