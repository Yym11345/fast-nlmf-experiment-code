"""
mlp_synth.py
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent / "Programmes"
RES_DIR = HERE / "results"

# Smoke mode (python mlp_synth.py --smoke) runs a tiny budget and writes to
# temporary filenames, so that verifying the plumbing never overwrites the
# finalised Fig. 5 or its result tables.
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
    NLMF / FAST_NLMF intermediate Jacobian (W2 transport, tanh') takes signed power of order alpha.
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
            # Intermediate factors (W2 transport, tanh') take signed power of order alpha
            delta2 = frac_power(e, 2 - alpha)
            delta1 = (frac_power(W2, alpha) * delta2) * tanh_derivative(v1) ** alpha

            s_h = frac_power(h, alpha)
            s_x = frac_power(x, alpha)

        elif mode == "FAST_NLMF":
            beta = 0.5 * (1 + e ** 2 / (1 + e ** 2))

            alpha_x = alpha + 1 - beta
            alpha_e = 1 + beta - alpha

            delta2 = frac_power(e, alpha_e)
            # Intermediate factors (W2 transport, tanh') follow input-side order
            # alpha_x (FastLMS convention: error side takes alpha_e,
            # input side takes alpha_x; for NLMF mode alpha_x=alpha).
            delta1 = (frac_power(W2, alpha_x) * delta2) * tanh_derivative(v1) ** alpha_x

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
    """Verify NLMF / NLMS consistency at alpha=1."""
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


def main():
    selftest_identity()

    monte = 300
    N = 100000
    L = 4
    H = 16

    mu = 0.0001
    alpha_nlmf = 0.95
    alpha_fast = 0.95
    sigma = 0.00001

    w_true_scale = 0.5
    w_init_scale = 0.2
    eps = 1e-6
    window_size = 500

    if SMOKE:
        monte = 3
        N = 2000

    np.random.seed(0)

    # Monte Carlo simulation
    modes = ["NLMS", "NLMF", "FAST_NLMF"]
    alphas = {"NLMS": 0.5, "NLMF": alpha_nlmf, "FAST_NLMF": alpha_fast}
    mse_all = {m: np.zeros(N) for m in modes}
    # per-run steady state, so that the ensemble mean is auditable run by run
    steady_start = int(0.9 * N)
    per_run = {m: np.zeros(monte) for m in modes}

    for mc in range(monte):
        print(f"Monte Carlo {mc + 1}/{monte}")

        X = np.random.randn(N, L)
        noise = np.sqrt(sigma) * np.random.randn(N)

        W1_true = w_true_scale * np.random.randn(H, L)
        b1_true = w_true_scale * np.random.randn(H)
        W2_true = w_true_scale * np.random.randn(H) / np.sqrt(H)
        b2_true = 0.0

        h_true = tanh_activation(X @ W1_true.T + b1_true)
        d = h_true @ W2_true + b2_true + noise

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

    # Plot
    plt.figure(figsize=(7.5, 4.5))
    styles = {
        "NLMS": ("b", "-", "MLP-NLMS-BP"),
        "NLMF": ("g", "-", "MLP-NLMF-BP"),
        "FAST_NLMF": ("r", "-", "MLP-Fast NLMF-BP"),
    }
    for m in modes:
        c, ls, lab = styles[m]
        sm = 10 * np.log10(moving_average(mse_all[m], window_size) + eps)
        plt.plot(sm, color=c, linestyle=ls, linewidth=1.6, label=lab)
    plt.xlabel("Iteration")
    plt.ylabel("Smoothed MSE / dB")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"mlp_synth{SUFFIX}.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print("Saved:", out_png)

    # Steady-state MSE
    print("\nSteady-state MSE (last 10%):")
    ensemble = {}
    for m in modes:
        v = 10 * np.log10(np.mean(mse_all[m][steady_start:]) + eps)
        ensemble[m] = v
        print(f"  {styles[m][2]:20s}: {v:.4f} dB")

    # ---- dump the numbers the article quotes, so they are auditable ----
    RES_DIR.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    with open(RES_DIR / f"mlp_synth_steady{SUFFIX}.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["mode", "legend", "ensemble_steady_dB",
                    "per_run_mean_dB", "per_run_std_dB", "n_runs", "N"])
        for m in modes:
            w.writerow([m, styles[m][2], f"{ensemble[m]:.4f}",
                        f"{per_run[m].mean():.4f}", f"{per_run[m].std(ddof=1):.4f}",
                        monte, N])
    print("Saved:", RES_DIR / f"mlp_synth_steady{SUFFIX}.csv")

    with open(RES_DIR / f"mlp_synth_per_run{SUFFIX}.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["mode", "run", "steady_dB"])
        for m in modes:
            for mc in range(monte):
                w.writerow([m, mc, f"{per_run[m][mc]:.6f}"])
    print("Saved:", RES_DIR / f"mlp_synth_per_run{SUFFIX}.csv")

    np.savez(RES_DIR / f"mlp_synth_curves{SUFFIX}.npz",
             **{m: mse_all[m] for m in modes})
    print("Saved:", RES_DIR / f"mlp_synth_curves{SUFFIX}.npz")


if __name__ == "__main__":
    main()
