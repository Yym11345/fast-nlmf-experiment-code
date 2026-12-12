"""Ordinary NumPy implementation for the Table 3 MLPs.

Wang et al. (2017), 10.1016/j.neunet.2017.02.007, Eqs. (20), (24).
For online regression we use a linear readout, tanh hidden layers and
biases as weights on constant inputs. One pre-update minimum over the
active parameters is held fixed per step. The caller's arrays are read only.
"""
from math import gamma

import numpy as np


def train_numpy(X, desired, init_params, mu, alpha):
    """Return pre-update e**2 and final (W, b) pairs with 2D/1D shapes."""
    if not (0 < alpha < 1 and np.isfinite(mu) and mu > 0):
        raise ValueError("Expected 0 < alpha < 1 and finite positive mu")
    if not 2 <= len(init_params) <= 4:
        raise ValueError("Expected one to three hidden layers")
    X = np.asarray(X, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    if X.ndim != 2 or desired.shape != (len(X),):
        raise ValueError("Expected X[N,p] and desired[N]")

    weights = [np.atleast_2d(np.array(w, dtype=np.float64, copy=True)) for w, _ in init_params]
    biases = [np.atleast_1d(np.array(b, dtype=np.float64, copy=True)) for _, b in init_params]
    width = X.shape[1]
    for W, b in zip(weights, biases):
        if W.shape != (b.size, width) or b.ndim != 1:
            raise ValueError("Incompatible weight and bias shapes")
        width = W.shape[0]
    if width != 1:
        raise ValueError("Expected a scalar output")

    coefficient = mu / gamma(2.0 - alpha)
    exponent = 1.0 - alpha
    last = len(weights) - 1
    mse = np.empty(len(X))
    for n, x in enumerate(X):
        activations = [x]
        for layer in range(last):
            z = weights[layer] @ activations[-1] + biases[layer]
            activations.append(np.tanh(z))
        y = (weights[last] @ activations[-1] + biases[last])[0]
        error = desired[n] - y
        mse[n] = error * error

        # All hidden signals are ordinary BP and use the old weights.
        signals = [None] * len(weights)
        signals[last] = np.array([error])
        for layer in range(last - 1, -1, -1):
            derivative = 1.0 - activations[layer + 1] ** 2
            signals[layer] = (weights[layer + 1].T @ signals[layer + 1]) * derivative

        lower = min(p.min() for p in weights + biases)
        for layer, (W, b) in enumerate(zip(weights, biases)):
            raw = np.outer(signals[layer], activations[layer])
            W += coefficient * np.power(W - lower, exponent) * raw
            b += coefficient * np.power(b - lower, exponent) * signals[layer]
    return mse, list(zip(weights, biases))


def train_mlp_falbp_plain(X, d, W1_init, b1_init, W2_init, b2_init, mu, alpha, eps):
    """Original single-hidden-layer call convention (half squared errors).

    eps is unused because the Wang update has no energy denominator.
    """
    params = [(W1_init, b1_init), (W2_init, b2_init)]
    mse, _ = train_numpy(X, d, params, mu, alpha)
    return 0.5 * mse


def train_mlp_deep_falbp_plain(X, d, init_params, mu, alpha, eps):
    """Original multilayer call convention (half squared errors)."""
    mse, _ = train_numpy(X, d, init_params, mu, alpha)
    return 0.5 * mse
