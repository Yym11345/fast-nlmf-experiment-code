import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# The article includes this figure from Figures/, so write it there rather than
# into whatever directory the script happens to be launched from.
FIG_DIR = Path(__file__).resolve().parent.parent / "Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RES = Path(__file__).resolve().parent / "results"
RES.mkdir(parents=True, exist_ok=True)


def frac_power(x, alpha):
    return np.sign(x) * (np.abs(x) ** alpha)


def moving_average(x, window_size=500):
    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left

    x_pad = np.pad(x, (pad_left, pad_right), mode='edge')
    kernel = np.ones(window_size) / window_size

    return np.convolve(x_pad, kernel, mode='valid')


# Parameters
monte = 500
N = 100000
L = 4

mu = 0.005
sigma = 0.00001
alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.55

w_true_scale = 0.5
w_init_scale = 0.1

eps = 1e-12
window_size = 500

np.random.seed(0)

# MSE storage
mse_NLMS = np.zeros(N)
mse_NLMF = np.zeros(N)
mse_fast_NLMF = np.zeros(N)

# Monte Carlo simulation
for m in range(monte):
    print(f"Monte Carlo {m + 1}/{monte}")

    # True nonlinear system
    w_true = w_true_scale * np.random.randn(L)

    # Input signal
    X = np.random.randn(N, L)

    # Observation noise
    noise = np.sqrt(sigma) * np.random.randn(N)

    # Desired signal
    d = np.tanh(X @ w_true) + noise

    # Same initial weight for all algorithms
    w_init = w_init_scale * np.random.randn(L)

    # Tanh-NLMS Algorithm
    w = w_init.copy()

    for n in range(N):
        x = X[n, :]

        u = w @ x
        y = np.tanh(u)
        e = d[n] - y

        # tanh'(u) = 1 - tanh(u)^2
        g = 1 - y ** 2

        denominator = x @ x + eps

        w = w + mu * e * g * x / denominator

        mse_NLMS[n] = mse_NLMS[n] + e ** 2

    # Tanh-NLMF Algorithm

    w = w_init.copy()

    for n in range(N):
        x = X[n, :]

        u = w @ x
        y = np.tanh(u)
        e = d[n] - y

        g = 1 - y ** 2

        s = frac_power(x, alpha)
        denominator = s @ s + eps

        w = w + mu * frac_power(e, 2 - alpha) * g * s / denominator

        mse_NLMF[n] = mse_NLMF[n] + e ** 2

    # Tanh-Fast NLMF Algorithm

    w = w_init.copy()

    for n in range(N):
        x = X[n, :]

        u = w @ x
        y = np.tanh(u)
        e = d[n] - y

        g = 1 - y ** 2

        e2 = e ** 2
        beta = 0.5 * (1 + e2 / (1 + e2))

        s = frac_power(x, alpha + 1 - beta)
        denominator = s @ s + eps

        w = w + mu * frac_power(e, 1 + beta - alpha) * g * s / denominator

        mse_fast_NLMF[n] = mse_fast_NLMF[n] + e2

    if (m + 1) % 50 == 0:
        np.savez(RES / ("tanh_curves_partial_a%0.2f.npz" % alpha),
                 NLMS=mse_NLMS / (m + 1),
                 NLMF=mse_NLMF / (m + 1),
                 FAST_NLMF=mse_fast_NLMF / (m + 1),
                 done=m + 1, alpha=alpha)

# Average MSE

mse_NLMS = mse_NLMS / monte
mse_NLMF = mse_NLMF / monte
mse_fast_NLMF = mse_fast_NLMF / monte

np.savez(RES / ("tanh_curves_a%0.2f.npz" % alpha),
         NLMS=mse_NLMS, NLMF=mse_NLMF, FAST_NLMF=mse_fast_NLMF,
         alpha=alpha, mu=mu, N=N, monte=monte)

# Smooth linear MSE first
# Then convert to dB
mse_NLMS_smooth = moving_average(mse_NLMS, window_size)
mse_NLMF_smooth = moving_average(mse_NLMF, window_size)
mse_fast_NLMF_smooth = moving_average(mse_fast_NLMF, window_size)

mse_NLMS_dB = 10 * np.log10(mse_NLMS_smooth + eps)
mse_NLMF_dB = 10 * np.log10(mse_NLMF_smooth + eps)
mse_fast_NLMF_dB = 10 * np.log10(mse_fast_NLMF_smooth + eps)

# Plot

plt.figure(figsize=(7.5, 4.5))

plt.plot(
    mse_NLMS_dB,
    color='b',
    linestyle='-',
    linewidth=1.8,
    label='Tanh-NLMS'
)

plt.plot(
    mse_NLMF_dB,
    color='g',
    linestyle='-.',
    linewidth=1.8,
    label='Tanh-NLMF'
)

plt.plot(
    mse_fast_NLMF_dB,
    color='r',
    linestyle='--',
    linewidth=1.8,
    label='Tanh-Fast NLMF'
)

plt.xlabel('Iteration', fontsize=12)
plt.ylabel('MSE / dB', fontsize=12)


plt.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)
plt.legend(fontsize=11)
plt.tight_layout()

plt.savefig(
    FIG_DIR / f'Tanh_System_Identification_N{N}_Monte{monte}.png',
    dpi=300,
    bbox_inches='tight'
)
print("Saved:", FIG_DIR / f'Tanh_System_Identification_N{N}_Monte{monte}.png')

plt.show()

# Steady-state MSE

steady_start = int(0.9 * N)

steady_NLMS = 10 * np.log10(np.mean(mse_NLMS[steady_start:]) + eps)
steady_NLMF = 10 * np.log10(np.mean(mse_NLMF[steady_start:]) + eps)
steady_fast_NLMF = 10 * np.log10(np.mean(mse_fast_NLMF[steady_start:]) + eps)

print("\nSteady-state MSE:")
print(f"Tanh-NLMS      : {steady_NLMS:.4f} dB")
print(f"Tanh-NLMF      : {steady_NLMF:.4f} dB")
print(f"Tanh-Fast NLMF : {steady_fast_NLMF:.4f} dB")