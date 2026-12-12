"""Numba kernel for Wang's weight-wise update on the Table 3 streams."""
import math

import numpy as np
from numba import njit


@njit(nogil=True)
def wang_mse(x, desired, weights, bias, widths, mu, alpha):
    """Return e**2 and final padded weights and biases. Only active entries count."""
    layers = len(widths) - 1
    if not (0.0 < alpha < 1.0 and mu > 0 and math.isfinite(mu)):
        raise ValueError("Invalid fractional order or learning rate")
    if not (2 <= layers <= 4 and widths[layers] == 1):
        raise ValueError("Expected one to three hidden layers with scalar readout")
    if len(x) != len(desired) or x.shape[1] != widths[0]:
        raise ValueError("Input size mismatch")
    if layers != weights.shape[0] or layers != bias.shape[0] or widths.min() <= 0:
        raise ValueError("Invalid layer dimensions")
    for layer in range(layers):
        if (widths[layer] > weights.shape[2] or widths[layer + 1] > weights.shape[1]
                or widths[layer + 1] > bias.shape[1]):
            raise ValueError("Parameter blocks too small")

    w = weights.copy()
    b = bias.copy()
    mse = np.empty(len(x))
    a = np.empty((layers + 1, widths.max()))
    delta = np.empty_like(a)
    scale = mu / math.gamma(2.0 - alpha)
    exponent = 1.0 - alpha
    for n in range(len(x)):
        lower = math.inf
        for j in range(widths[0]):
            a[0, j] = x[n, j]
        # Gather the global active minimum from the same parameter snapshot.
        for layer in range(layers):
            for i in range(widths[layer + 1]):
                lower = min(lower, b[layer, i])
                z = 0.0
                for j in range(widths[layer]):
                    value = w[layer, i, j]
                    lower = min(lower, value)
                    z += value * a[layer, j]
                z += b[layer, i]
                a[layer + 1, i] = z if layer + 1 == layers else math.tanh(z)

        error = desired[n] - a[layers, 0]
        mse[n] = error * error
        delta[layers, 0] = error
        for layer in range(layers - 1, 0, -1):
            for j in range(widths[layer]):
                transport = 0.0
                for i in range(widths[layer + 1]):
                    transport += w[layer, i, j] * delta[layer + 1, i]
                delta[layer, j] = transport * (1.0 - a[layer, j] ** 2)

        # Wang Eqs. (20), (24), extended to all layers and bias coordinates.
        for layer in range(layers):
            for i in range(widths[layer + 1]):
                direction = scale * delta[layer + 1, i]
                for j in range(widths[layer]):
                    distance = w[layer, i, j] - lower
                    w[layer, i, j] += direction * a[layer, j] * distance ** exponent
                b[layer, i] += direction * (b[layer, i] - lower) ** exponent
    return mse, w, b
