"""Compiled double-hidden-layer ablation kernel from run_ablations.py."""
import math

import numpy as np
from numba import njit
from rerun_kernels import signed_power


MU, ALPHA, EPS = 1e-4, .95, 1e-6


@njit(nogil=True)
def ablation_mse(x, desired, weights, bias, widths, fractional_transport, normalise):
    w, b = weights.copy(), bias.copy()
    activations = np.empty((len(widths), w.shape[1]))
    delta = np.empty_like(activations)
    local_input = np.empty(w.shape[2])
    mse = np.full(len(desired), np.nan)
    layers = len(widths) - 1
    for n in range(len(desired)):
        activations[0, :widths[0]] = x[n]
        for layer in range(layers):
            for i in range(widths[layer+1]):
                z = 0.0
                for j in range(widths[layer]):
                    z += w[layer,i,j] * activations[layer,j]
                z += b[layer,i]
                activations[layer+1,i] = z if layer == layers-1 else np.tanh(z)
        error = desired[n] - activations[layers,0]
        square = error * error
        if not np.isfinite(square):
            break
        mse[n] = square
        beta = 0.5 * (1.0 + square/(1.0+square))
        input_order, error_order = ALPHA+1.0-beta, 1.0+beta-ALPHA
        transport_order = input_order if fractional_transport else 1.0

        delta[layers,0] = signed_power(error,error_order)
        for layer in range(layers-1,0,-1):
            for j in range(widths[layer]):
                propagated = 0.0
                for i in range(widths[layer+1]):
                    propagated += signed_power(w[layer,i,j],transport_order)*delta[layer+1,i]
                jacobian = 1.0 - activations[layer,j]*activations[layer,j]
                delta[layer,j] = propagated*signed_power(jacobian,transport_order)

        for layer in range(layers):
            energy = 0.0
            for j in range(widths[layer]):
                local_input[j] = signed_power(activations[layer,j],input_order)
                energy += local_input[j]*local_input[j]
            denominator = energy+EPS if normalise else 1.0
            for i in range(widths[layer+1]):
                signal = delta[layer+1,i]
                for j in range(widths[layer]):
                    w[layer,i,j] += MU*(signal*local_input[j])/denominator
                b[layer,i] += MU*signal
    return mse
