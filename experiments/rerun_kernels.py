"""Compiled float64 updates for the fixed-protocol experiments."""
import math

import numpy as np
from numba import njit
from wang_kernel import wang_mse


@njit(inline="always")
def signed_power(x, q):
    if q == 1.0:
        return x
    return math.copysign(abs(x) ** q, x)


@njit(nogil=True)
def tanh_mse(x, desired, initial, method, alpha):
    w = initial.copy()
    mse = np.empty(len(desired))
    s = np.empty(len(w))
    for n in range(len(desired)):
        u = 0.0
        for j in range(len(w)):
            u += w[j] * x[n, j]
        y = math.tanh(u)
        error = desired[n] - y
        mse[n] = error * error
        if method == 0:
            qx, qe = 1.0, 1.0
        elif method == 1:
            qx, qe = alpha, 2.0 - alpha
        else:
            beta = 0.5 * (1.0 + mse[n] / (1.0 + mse[n]))
            qx, qe = alpha + 1.0 - beta, 1.0 + beta - alpha
        energy = 0.0
        for j in range(len(w)):
            s[j] = signed_power(x[n, j], qx)
            energy += s[j] * s[j]
        gain = 0.005 * signed_power(error, qe) * (1.0 - y * y)
        for j in range(len(w)):
            w[j] += gain * s[j] / (energy + 1e-12)
    return mse


@njit(nogil=True)
def deep_mse(x, desired, weights, bias, widths, method, mu, alpha):
    """Methods: NLMS, NLMF, Fast NLMF, Wang FAL-BP, Momentum, Adam."""
    if method == 3:
        mse, w, b = wang_mse(x, desired, weights, bias, widths, mu, alpha)
        return mse, w, b, np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)
    w, b = weights.copy(), bias.copy()
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    a = np.zeros((len(widths), w.shape[1]))
    delta = np.zeros_like(a)
    transformed = np.empty(w.shape[2])
    mse = np.empty(len(desired))
    layers = len(widths) - 1
    normalised = method <= 2
    for n in range(len(desired)):
        a[0, :widths[0]] = x[n]
        for layer in range(layers):
            for i in range(widths[layer + 1]):
                z = 0.0
                for j in range(widths[layer]):
                    z += w[layer, i, j] * a[layer, j]
                z += b[layer, i]
                a[layer + 1, i] = z if layer == layers - 1 else math.tanh(z)
        error = desired[n] - a[layers, 0]
        mse[n] = error * error
        qx, qe = 1.0, 1.0
        if method == 1:
            qx, qe = alpha, 2.0 - alpha
        elif method == 2:
            beta = 0.5 * (1.0 + mse[n] / (1.0 + mse[n]))
            qx, qe = alpha + 1.0 - beta, 1.0 + beta - alpha
        delta[layers, 0] = signed_power(error, qe)
        # All deltas use the parameters from before the update.
        for layer in range(layers - 1, 0, -1):
            for j in range(widths[layer]):
                transport = 0.0
                for i in range(widths[layer + 1]):
                    transport += signed_power(w[layer, i, j], qx) * delta[layer + 1, i]
                jacobian = 1.0 - a[layer, j] * a[layer, j]
                delta[layer, j] = transport * signed_power(jacobian, qx)
        if method == 5:
            c1, c2 = 1.0 - 0.9 ** (n + 1), 1.0 - 0.999 ** (n + 1)
        for layer in range(layers):
            energy = 0.0
            for j in range(widths[layer]):
                transformed[j] = signed_power(a[layer, j], qx)
                energy += transformed[j] * transformed[j]
            denominator = energy + 1e-6 if normalised else 1.0
            for i in range(widths[layer + 1]):
                signal = delta[layer + 1, i]
                for j in range(widths[layer]):
                    g = -signal * transformed[j]
                    if method == 5:
                        mw[layer, i, j] = 0.9 * mw[layer, i, j] + (1.0 - 0.9) * g
                        vw[layer, i, j] = 0.999 * vw[layer, i, j] + (1.0 - 0.999) * (g * g)
                        w[layer, i, j] -= mu * (mw[layer, i, j] / c1) / (math.sqrt(vw[layer, i, j] / c2) + 1e-8)
                    elif method == 4:
                        vw[layer, i, j] = 0.9 * vw[layer, i, j] + g
                        w[layer, i, j] -= mu * vw[layer, i, j]
                    else:
                        w[layer, i, j] -= mu * g / denominator
                if method == 5:
                    mb[layer, i] = 0.9 * mb[layer, i] - (1.0 - 0.9) * signal
                    vb[layer, i] = 0.999 * vb[layer, i] + (1.0 - 0.999) * (signal * signal)
                    b[layer, i] -= mu * (mb[layer, i] / c1) / (math.sqrt(vb[layer, i] / c2) + 1e-8)
                elif method == 4:
                    vb[layer, i] = 0.9 * vb[layer, i] - signal
                    b[layer, i] -= mu * vb[layer, i]
                else:
                    b[layer, i] += mu * signal
    return mse, w, b, mw, vw, mb, vb
