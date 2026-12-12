"""Short deterministic checks of the Wang update and the timing protocol."""
from run_matched_timing import (ALPHA, MU, TARGET_DB, WINDOW, call, deep_input,
                                locate, stats, timing_orders, trainer)
from falbp import train_mlp_falbp, train_numpy
from mlp_deep_synth import train_mlp_deep
from rerun_kernels import deep_mse
from table3_falbp import MU as WANG_MU, network, padded

import numpy as np


def check_wang():
    rng = np.random.RandomState(17)
    x, d = rng.randn(128, 4), rng.randn(128)
    for depth in (1, 2, 3):
        init = network(rng, depth, False)
        w, b, widths = padded(init)
        # A sentinel in padding must never influence the active minimum.
        w[0, 0, -1], b[-1, -1] = -1000, -2000
        before = w.copy(), b.copy()
        expected, final = train_numpy(x, d, init, WANG_MU, ALPHA)
        actual, wf, bf, *_ = deep_mse(x, d, w, b, widths, 3, WANG_MU, ALPHA)
        np.testing.assert_array_equal(w, before[0])
        np.testing.assert_array_equal(b, before[1])
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        for i, (weights, bias) in enumerate(final):
            np.testing.assert_allclose(wf[i, :weights.shape[0], :weights.shape[1]],
                                       weights, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(bf[i, :len(bias)], bias, rtol=1e-10, atol=1e-12)
        half = train_mlp_deep(x, d, init, WANG_MU, ALPHA, 1e-6, mode="FALBP")
        np.testing.assert_allclose(2 * half, expected)
        if depth == 1:
            (w1, b1), (w2, b2) = init
            half = train_mlp_falbp(x, d, w1, b1, w2[0], b2[0], WANG_MU, ALPHA, 1e-6)
            np.testing.assert_allclose(2 * half, expected)


def check_timing():
    _, depth, x, desired, w, b, widths, init = next(deep_input())
    stats.check(depth == 2 and MU == 0.001, "Unexpected matched workload")
    for index in timing_orders()[0]:
        hit, prefix = locate(x, desired, w, b, widths, index)
        observed, _ = call(trainer(stats.CORE[index], x, desired, init, hit))
        np.testing.assert_allclose(observed, prefix, rtol=1e-7, atol=1e-11)
        stats.check(stats.metrics(observed, WINDOW, TARGET_DB)[2] == hit,
                    f"Crossing mismatch for {stats.CORE[index]}")


if __name__ == "__main__":
    check_wang()
    check_timing()
    print("Wang updates at all three depths and one matched timing group passed.")
