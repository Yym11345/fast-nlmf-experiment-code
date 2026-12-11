"""
falbp.py

The fractional-order gradient rule of

    J. Wang, Y. Wen, Y. Gou, Z. Ye, H. Chen, "Fractional-order gradient
    descent learning of BP neural networks with Caputo derivative",
    Neural Networks 89 (2017) 19-30,

reference [33] of the article.

How the rule is fixed
---------------------
[36] (Zhou et al., Neurocomputing 132520) classifies the published
fractional-order backpropagation methods into four cases according to where
the fractional differentiation is applied, and places [33] and [34]
(Lou et al., CCDC 2022) in Case 4: the fractional differentiation is applied
to the loss only, and the backward chain towards the intermediate and leaf
nodes is integer order.  This is the structure implemented here.

Concretely, the fractional-order gradient of the quadratic error is the
Caputo derivative of $\\tfrac{1}{2}e^2$ evaluated through the leading term of
its Taylor expansion, which is proportional to $\\mathrm{sign}(e)|e|^{2-\\alpha}$.
The Gamma coefficient of that expansion is a constant for a given order, and
[36] observes that in this family it is merged into the step size; it is
therefore not reproduced separately here.

Scope of the comparison
-----------------------
The rule is embedded in the normalised update of this article, so that the
only difference with respect to NLMS is the treatment of the order: the error
is raised to a fractional power, while the hidden-layer chain and the
input-side powers remain integer order.  This isolates the contribution of
differentiating the hidden-layer intermediates fractionally, which is the
mechanism the present rule claims.  A plain unnormalised backpropagation
with the same fractional gradient would confound the order with the absence
of the per-layer energy normalisation.

At $\\alpha=1$ the rule degenerates to NLMS exactly, which `selftest_alpha1`
verifies against the NLMS implementations of the article.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def frac_power(x, alpha):
    return np.sign(x) * np.abs(x) ** alpha


def train_linear_falbp(X, d, w_init, mu, alpha, eps):
    """One online pass of the Case-4 fractional rule on the linear system
    identification task of Section 5.1.

    The integer-order input side is kept, only the error is raised to the
    fractional power, so that at alpha = 1 the rule is NLMS.
    """
    N = X.shape[0]
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        e = d[n] - w @ x
        w = w + mu * frac_power(e, 2 - alpha) * x / (x @ x + eps)
        out[n] = e ** 2
    return out


def train_mlp_falbp(X, d, W1_init, b1_init, W2_init, b2_init,
                     mu, alpha, eps):
    """One online pass of the Case-4 fractional rule on the one-hidden-layer
    MLP of Section 5.3.

    The error is raised to the fractional power; the hidden-layer chain and
    the input-side powers are integer order, as in the NLMS branch of the
    article.  At alpha = 1 the rule is NLMS.
    """
    N = X.shape[0]
    W1 = W1_init.copy()
    b1 = b1_init.copy()
    W2 = W2_init.copy()
    b2 = float(b2_init)
    mse = np.zeros(N)

    for n in range(N):
        x = X[n, :]

        v1 = W1 @ x + b1
        h = np.tanh(v1)
        y = W2 @ h + b2
        e = d[n] - y

        delta2 = frac_power(e, 2 - alpha)
        delta1 = (W2 * delta2) * (1.0 - h ** 2)

        norm_h = h @ h + eps
        norm_x = x @ x + eps

        W2 = W2 + mu * delta2 * h / norm_h
        b2 = b2 + mu * delta2
        W1 = W1 + mu * np.outer(delta1, x) / norm_x
        b1 = b1 + mu * delta1

        mse[n] = 0.5 * e ** 2

    return mse


def train_linear_falbp_plain(X, d, w_init, mu, alpha, eps):
    """The rule of [33] as published on the linear task.

    The Caputo fractional gradient of the quadratic error is used at the root
    node (the output error), the input side is integer order, and the update
    is plain gradient descent: no per-layer energy normalisation.
    """
    N = X.shape[0]
    w = w_init.copy()
    out = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        e = d[n] - w @ x
        w = w + mu * frac_power(e, 2 - alpha) * x
        out[n] = e ** 2
    return out


def train_mlp_falbp_plain(X, d, W1_init, b1_init, W2_init, b2_init,
                          mu, alpha, eps):
    """The rule of [33] as published on the one-hidden-layer MLP.

    Fractional gradient at the root node, integer-order backward chain, plain
    backpropagation without the per-layer energy normalisation of the article.
    """
    N = X.shape[0]
    W1 = W1_init.copy()
    b1 = b1_init.copy()
    W2 = W2_init.copy()
    b2 = float(b2_init)
    mse = np.zeros(N)

    for n in range(N):
        x = X[n, :]

        v1 = W1 @ x + b1
        h = np.tanh(v1)
        y = W2 @ h + b2
        e = d[n] - y

        delta2 = frac_power(e, 2 - alpha)
        delta1 = (W2 * delta2) * (1.0 - h ** 2)

        W2 = W2 + mu * delta2 * h
        b2 = b2 + mu * delta2
        W1 = W1 + mu * np.outer(delta1, x)
        b1 = b1 + mu * delta1

        mse[n] = 0.5 * e ** 2

    return mse


def train_mlp_deep_falbp_plain(X, d, init_params, mu, alpha, eps):
    """The rule of [33] as published on an M-hidden-layer MLP.

    Same structure as the one-hidden-layer case: the fractional gradient is
    applied to the output error only, the backward chain to the intermediate
    and leaf nodes is integer order, and the update is plain SGD.
    """
    n_s = X.shape[0]
    M = len(init_params) - 1
    W = [p[0].copy() for p in init_params]
    b = [p[1].copy() for p in init_params]
    mse = np.zeros(n_s)

    for n in range(n_s):
        a = [X[n]]
        tp = []
        for l in range(M):
            v = W[l] @ a[l] + b[l]
            a_l = np.tanh(v)
            a.append(a_l)
            tp.append(1.0 - a_l ** 2)
        y = float((W[M] @ a[M] + b[M])[0])
        e = d[n] - y

        deltas = [None] * (M + 1)
        deltas[M] = np.array([frac_power(e, 2 - alpha)])
        for l in range(M, 0, -1):
            deltas[l - 1] = (W[l].T @ deltas[l]) * tp[l - 1]

        for l in range(M + 1):
            W[l] = W[l] + mu * np.outer(deltas[l], a[l])
            b[l] = b[l] + mu * deltas[l]

        mse[n] = 0.5 * e ** 2

    return mse


def selftest_alpha1():
    """At alpha = 1 the Case-4 rule must reproduce NLMS exactly."""
    from mlp_synth_baselines import train_mlp_bp

    rng = np.random.RandomState(0)
    N, L, H = 500, 4, 16
    X = rng.randn(N, L)
    w_true = 2 * rng.randn(L)
    d = X @ w_true + 0.003 * rng.randn(N)
    w_init = 10 * rng.randn(L)

    # the NLMS rule of the article, written out here so that the check does
    # not depend on the experiment scripts
    w = w_init.copy()
    nlms = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        e = d[n] - w @ x
        w = w + 0.005 * e * x / (x @ x + 1e-12)
        nlms[n] = e ** 2

    a = train_linear_falbp(X, d, w_init, mu=0.005, alpha=1.0, eps=1e-12)
    assert np.allclose(a, nlms, rtol=0, atol=1e-18), "linear: FALBP(alpha=1) != NLMS"
    print("[selftest] linear: FAL-BP(alpha=1) == NLMS  [OK]")

    W1i = 0.2 * rng.randn(H, L)
    b1i = np.zeros(H)
    W2i = 0.2 * rng.randn(H) / np.sqrt(H)
    a = train_mlp_falbp(X, d, W1i, b1i, W2i, 0.0, mu=1e-4, alpha=1.0, eps=1e-6)
    b = train_mlp_bp(X, d, W1i, b1i, W2i, 0.0, mu=1e-4, alpha=0.5, eps=1e-6,
                     mode="NLMS")
    assert np.allclose(a, b, rtol=0, atol=1e-18), "MLP: FALBP(alpha=1) != NLMS"
    print("[selftest] MLP: FAL-BP(alpha=1) == NLMS  [OK]")
    return True


def selftest_plain_alpha1():
    """At alpha = 1 the plain rule must reproduce plain backpropagation."""
    rng = np.random.RandomState(0)
    N, L, H = 500, 4, 16
    X = rng.randn(N, L)
    w_true = 2 * rng.randn(L)
    d = X @ w_true + 0.003 * rng.randn(N)
    w_init = 10 * rng.randn(L)

    # plain gradient descent, written out here
    w = w_init.copy()
    ref = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        e = d[n] - w @ x
        w = w + 0.005 * e * x
        ref[n] = e ** 2
    a = train_linear_falbp_plain(X, d, w_init, mu=0.005, alpha=1.0, eps=1e-12)
    assert np.allclose(a, ref, rtol=0, atol=1e-18), "linear: plain != plain BP"
    print("[selftest] linear: FAL-BP plain(alpha=1) == plain BP  [OK]")

    W1i = 0.2 * rng.randn(H, L)
    b1i = np.zeros(H)
    W2i = 0.2 * rng.randn(H) / np.sqrt(H)
    W1 = W1i.copy()
    b1 = b1i.copy()
    W2 = W2i.copy()
    b2 = 0.0
    ref = np.zeros(N)
    for n in range(N):
        x = X[n, :]
        h = np.tanh(W1 @ x + b1)
        e = d[n] - (W2 @ h + b2)
        d2 = e
        d1 = (W2 * d2) * (1.0 - h ** 2)
        W2 = W2 + 1e-4 * d2 * h
        b2 = b2 + 1e-4 * d2
        W1 = W1 + 1e-4 * np.outer(d1, x)
        b1 = b1 + 1e-4 * d1
        ref[n] = 0.5 * e ** 2
    a = train_mlp_falbp_plain(X, d, W1i, b1i, W2i, 0.0, mu=1e-4, alpha=1.0,
                              eps=1e-6)
    assert np.allclose(a, ref, rtol=0, atol=1e-18), "MLP: plain != plain BP"
    print("[selftest] MLP: FAL-BP plain(alpha=1) == plain BP  [OK]")

    # the deep case, M = 2
    init = [(0.2 * rng.randn(H, L), np.zeros(H)),
            (0.2 * rng.randn(H, H), np.zeros(H)),
            (0.2 * rng.randn(1, H) / np.sqrt(H), np.zeros(1))]
    W = [p[0].copy() for p in init]
    b = [p[1].copy() for p in init]
    ref = np.zeros(N)
    for n in range(N):
        a_ = [X[n]]
        tp = []
        for l in range(2):
            v = W[l] @ a_[l] + b[l]
            al = np.tanh(v)
            a_.append(al)
            tp.append(1.0 - al ** 2)
        y = float((W[2] @ a_[2] + b[2])[0])
        e = d[n] - y
        deltas = [None] * 3
        deltas[2] = np.array([e])
        for l in (2, 1):
            deltas[l - 1] = (W[l].T @ deltas[l]) * tp[l - 1]
        for l in range(3):
            W[l] = W[l] + 1e-4 * np.outer(deltas[l], a_[l])
            b[l] = b[l] + 1e-4 * deltas[l]
        ref[n] = 0.5 * e ** 2
    a = train_mlp_deep_falbp_plain(X, d, init, mu=1e-4, alpha=1.0, eps=1e-6)
    assert np.allclose(a, ref, rtol=0, atol=1e-18), "deep: plain != plain BP"
    print("[selftest] deep MLP: FAL-BP plain(alpha=1) == plain BP  [OK]")
    return True


if __name__ == "__main__":
    selftest_alpha1()
    selftest_plain_alpha1()
