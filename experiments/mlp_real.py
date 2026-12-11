"""
mlp_real.py
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
HERE = Path(__file__).resolve().parent
FIG_DIR = PROJECT_DIR / "Programmes"
RES_DIR = HERE / "results"

SAVE_FIG = True
SHOW_FIG = False

# Smoke mode (python mlp_real.py --smoke) runs a tiny budget and writes to
# temporary filenames, so that verifying the plumbing never overwrites the
# finalised Fig. 6 or its result tables.
SMOKE = "--smoke" in sys.argv
SUFFIX = "_smoke" if SMOKE else ""


# Helper functions
def frac_power(x, alpha):

    return np.sign(x) * (np.abs(x) ** alpha)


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


def train_mlp_bp(
    X,
    d,
    W1_init,
    b1_init,
    W2_init,
    b2_init,
    mu,
    alpha,
    eps,
    mode="NLMS",
):
    """
    Train one-hidden-layer MLP using BP-type adaptive algorithms.
    Supported modes: "NLMS", "NLMF", "FAST_NLMF".
    The intermediate Jacobian of NLMF / FAST_NLMF (W2 transport, tanh')
    takes signed power of the input-side order alpha_x (for NLMF,
    alpha_x=alpha).
    Single online pass (real time series: no shuffle, no replay).
    """
    N = X.shape[0]

    W1 = W1_init.copy()
    b1 = b1_init.copy()
    W2 = W2_init.copy()
    b2 = float(b2_init)

    mse = np.zeros(N)

    for n in range(N):
        x = X[n, :]

        # Forward pass
        v1 = W1 @ x + b1
        h = tanh_activation(v1)
        y = W2 @ h + b2

        # Error
        e = d[n] - y

        if mode == "NLMS":
            delta2 = e
            delta1 = (W2 * delta2) * tanh_derivative(v1)

            s_h = h
            s_x = x

        elif mode == "NLMF":
            delta2 = frac_power(e, 2 - alpha)
            # Intermediate factors (W2 transport, tanh') take signed power of order alpha
            delta1 = (frac_power(W2, alpha) * delta2) \
                * tanh_derivative(v1) ** alpha

            s_h = frac_power(h, alpha)
            s_x = frac_power(x, alpha)

        elif mode == "FAST_NLMF":
            beta = 0.5 * (1 + e ** 2 / (1 + e ** 2))

            alpha_x = alpha + 1 - beta
            alpha_e = 1 + beta - alpha

            delta2 = frac_power(e, alpha_e)
            # Intermediate factors (W2 transport, tanh') follow input-side order
            # alpha_x (FastLMS convention: error side takes alpha_e,
            # input side takes alpha_x; for NLMF, alpha_x=alpha).
            delta1 = (frac_power(W2, alpha_x) * delta2) \
                * tanh_derivative(v1) ** alpha_x

            s_h = frac_power(h, alpha_x)
            s_x = frac_power(x, alpha_x)

        else:
            raise ValueError("Unsupported mode.")

        # Normalization terms
        norm_h = s_h @ s_h + eps
        norm_x = s_x @ s_x + eps

        # Update output layer
        W2 = W2 + mu * delta2 * s_h / norm_h
        b2 = b2 + mu * delta2

        # Update hidden layer
        W1 = W1 + mu * np.outer(delta1, s_x) / norm_x
        b1 = b1 + mu * delta1

        # Instantaneous cost J_n = (1/2) e_n^2
        mse[n] = 0.5 * e ** 2

    return mse


def selftest_identity():
    """At alpha=1, signed power degenerates to identity, so NLMF must exactly match NLMS."""
    rng = np.random.RandomState(123)
    N_t, L_t, H_t = 2000, 4, 16
    X = rng.randn(N_t, L_t)
    W1t = 0.5 * rng.randn(H_t, L_t)
    b1t = 0.5 * rng.randn(H_t)
    W2t = 0.5 * rng.randn(H_t) / np.sqrt(H_t)
    d = tanh_activation(X @ W1t.T + b1t) @ W2t

    W1i = 0.2 * rng.randn(H_t, L_t)
    b1i = np.zeros(H_t)
    W2i = 0.2 * rng.randn(H_t) / np.sqrt(H_t)

    m_frac = train_mlp_bp(X, d, W1i, b1i, W2i, 0.0, 1e-4, 1.0, 1e-6, mode="NLMF")
    m_nlms = train_mlp_bp(X, d, W1i, b1i, W2i, 0.0, 1e-4, 1.0, 1e-6, mode="NLMS")
    assert np.allclose(m_frac, m_nlms), "alpha=1: NLMF != NLMS!"
    print("[selftest] alpha=1: NLMF == NLMS  [OK]")


# Data loading (identical to MLP_realdata_ETTh1.py)
def find_data_file():
    for base in (DATA_DIR, Path(__file__).resolve().parent, Path.cwd()):
        p = base / "ETTh1.csv"
        if p.exists():
            return p
    raise FileNotFoundError(f"Data file not found: {DATA_DIR / 'ETTh1.csv'}")


def load_etth1_ot(L):
    """ETTh1 OT column -> (X, d). z-score normalisation, stats estimated on the first 70% segment only."""
    csv_path = find_data_file()

    df = pd.read_csv(csv_path)
    if "OT" not in df.columns:
        raise ValueError("OT column not found in ETTh1.csv.")

    ot = df["OT"].astype(float).to_numpy()

    n_cal = int(len(ot) * 0.7)
    mu_ot = ot[:n_cal].mean()
    sd_ot = ot[:n_cal].std()
    if sd_ot < 1e-12:
        sd_ot = 1.0
    ot = (ot - mu_ot) / sd_ot

    # x_n = [OT_n, ..., OT_{n+L-1}], d_n = OT_{n+L} (one-step ahead)
    n_samples = len(ot) - L
    X = np.empty((n_samples, L))
    for i in range(n_samples):
        X[i] = ot[i:i + L]
    d = ot[L:].copy()

    print("Data file:", csv_path)
    print(f"OT series length {len(ot)}, window L={L} -> {n_samples} samples")
    print(f"z-score mean/std (first 70% segment): {mu_ot:.4f} / {sd_ot:.4f}")

    return X, d


def main():
    selftest_identity()

    # Parameters (same as in MLP_realdata_ETTh1.py)
    monte = 500
    L = 4
    H = 16

    mu = 0.0001
    alpha_nlmf = 0.95
    alpha_fast = 0.95

    w_init_scale = 0.2
    eps = 1e-6

    window_size = 1000   # smoother display

    if SMOKE:
        monte = 3

    np.random.seed(0)

    X, d = load_etth1_ot(L)
    N = X.shape[0]

    # NLMS baseline + two fractional-order modes (intermediate factors all use signed power)
    modes = ["NLMS", "NLMF", "FAST_NLMF"]
    alphas = {"NLMS": 0.5, "NLMF": alpha_nlmf, "FAST_NLMF": alpha_fast}
    mse_all = {m: np.zeros(N) for m in modes}
    # per-run steady state, so that the ensemble mean is auditable run by run
    steady_start = int(0.9 * N)
    per_run = {m: np.zeros(monte) for m in modes}

    # Monte Carlo simulation (real data is fixed; only weights are re-initialised)
    for mc in range(monte):
        print(f"Monte Carlo {mc + 1}/{monte}")

        # Same initial weights for fair comparison
        W1_init = w_init_scale * np.random.randn(H, L)
        b1_init = np.zeros(H)

        W2_init = w_init_scale * np.random.randn(H) / np.sqrt(H)
        b2_init = 0.0

        for m in modes:
            run_mse = train_mlp_bp(
                X=X, d=d,
                W1_init=W1_init, b1_init=b1_init,
                W2_init=W2_init, b2_init=b2_init,
                mu=mu, alpha=alphas[m], eps=eps, mode=m,
            )
            mse_all[m] += run_mse
            per_run[m][mc] = 10 * np.log10(np.mean(run_mse[steady_start:]) + eps)

    for m in modes:
        mse_all[m] /= monte
        assert np.all(np.isfinite(mse_all[m])), f"{m} contains NaN/Inf!"

    # Smooth linear MSE first, then convert to dB
    smooth_dB = {
        m: 10 * np.log10(moving_average(mse_all[m], window_size) + eps)
        for m in modes
    }

    # Plot
    plt.figure(figsize=(7.5, 4.5))
    styles = {"NLMS": ("b", "MLP-NLMS-BP"),
              "NLMF": ("g", "MLP-NLMF-BP"),
              "FAST_NLMF": ("r", "MLP-Fast NLMF-BP")}
    for m in modes:
        c, lab = styles[m]
        plt.plot(smooth_dB[m], c, linewidth=1.8, label=lab)
    plt.xlabel("Iteration")
    plt.ylabel("Smoothed MSE / dB")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if SAVE_FIG:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        out_png = FIG_DIR / f"MLP_realdata_ETTh1{SUFFIX}.png"
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
        print("Saved:", out_png)
    if SHOW_FIG:
        plt.show()
    plt.close()

    # Steady-state MSE (last 10% of samples)
    steady_start = int(0.9 * N)
    print("\nSteady-state MSE (last 10% of samples):")
    ensemble = {}
    for m in modes:
        v = 10 * np.log10(np.mean(mse_all[m][steady_start:]) + eps)
        ensemble[m] = v
        print(f"  {styles[m][1]:16s}: {v:.4f} dB")

    # ---- dump the numbers the article quotes, so they are auditable ----
    RES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"mode": m, "legend": styles[m][1],
         "ensemble_steady_dB": round(ensemble[m], 4),
         "per_run_mean_dB": round(float(per_run[m].mean()), 4),
         "per_run_std_dB": round(float(per_run[m].std(ddof=1)), 4),
         "n_runs": monte, "N": N}
        for m in modes
    ]).to_csv(RES_DIR / f"mlp_real_steady{SUFFIX}.csv", index=False)
    print("Saved:", RES_DIR / f"mlp_real_steady{SUFFIX}.csv")

    rows = [{"mode": m, "run": mc, "steady_dB": round(float(per_run[m][mc]), 6)}
            for m in modes for mc in range(monte)]
    pd.DataFrame(rows).to_csv(RES_DIR / f"mlp_real_per_run{SUFFIX}.csv", index=False)
    print("Saved:", RES_DIR / f"mlp_real_per_run{SUFFIX}.csv")

    np.savez(RES_DIR / f"mlp_real_curves{SUFFIX}.npz",
             **{m: mse_all[m] for m in modes})
    print("Saved:", RES_DIR / f"mlp_real_curves{SUFFIX}.npz")


if __name__ == "__main__":
    main()
