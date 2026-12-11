"""
sweep_fairness_deep_baselines.py

SGD with momentum and Adam added to the deep MLP of Section 5.6 (M = 2 and
M = 3 hidden layers), under the matched-steady-state protocol of
`sweep_fairness_deep.py`.

The four adaptive rules of that script are already matched at mu = 1e-3.  The
two first-order optimisers are unnormalised, so they cannot reuse that step
size and each of them gets its own, selected by the same flatness criterion
and by the distance of its level to the level the adaptive family shares.

The data stream is the one of `sweep_fairness_deep.full()`: seed 0, then per
run X, the observation noise, and per depth the teacher and the student
initialisation.  The rules consume no random numbers, so replaying the stream
and running only the two new rules pairs them with the published per-run
records on (depth, run).

Usage:
    python sweep_fairness_deep_baselines.py --selftest
    python sweep_fairness_deep_baselines.py --probe
"""
import sys
import time
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mlp_deep_synth import (make_teacher, make_student_init, teacher_output,
                            train_mlp_deep, moving_average)
from mlp_deep_synth import RES_DIR

L, H = 4, 16
ALPHA = 0.95
SIGMA = 1e-5
EPS = 1e-6
DEPTHS = [2, 3]
N = 50000

BETA_M = 0.9                          # momentum, as in mlp_synth_baselines
BETA1, BETA2, EPS_A = 0.9, 0.999, 1e-8   # Adam, as in mlp_synth_baselines

PROBE_MONTE = 3
PROBE_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]

# ---- the reported experiment: equal steady state, transient only ----
OPTIMISERS = ["momentum", "adam"]
SCAN_MONTE = 10
FULL_MONTE = 100
# The grid stays in the neighbourhood where the level of each optimiser is
# close to the level of the adaptive family; step sizes that settle much lower
# are deliberately not part of this comparison, which is about the transient
# at equal steady state and not about the best attainable level.
SCAN_GRID = {"momentum": [3e-5, 5e-5, 7e-5, 1e-4, 2e-4],
             "adam": [1e-5, 1.5e-5, 2e-5, 3e-5, 5e-5]}
LEVEL_BAND = 0.35          # dB, the width of the matched band
SLOPE_MAX = 0.1            # dB per 1e4 iterations across the final 10 %


def train_mlp_deep_plain(X, d, init_params, mu, optimiser="momentum"):
    """Unnormalised first-order SGD with momentum or Adam on an M-hidden-layer
    MLP.

    The deltas are those of the NLMS branch of `train_mlp_deep` (q_x = q_e = 1)
    without the per-layer energy normalisation, so the gradient of J = 1/2 e^2
    is g_W[l] = -outer(delta_l, a_l) and g_b[l] = -delta_l.  The optimiser
    state is carried across samples and reset at the start of every run; the
    bias correction of Adam must not be dropped.
    """
    n_s = X.shape[0]
    M = len(init_params) - 1
    W = [p[0].copy() for p in init_params]
    b = [p[1].copy() for p in init_params]

    mse = np.zeros(n_s)

    if optimiser == "momentum":
        vW = [np.zeros_like(w) for w in W]
        vb = [np.zeros_like(bb) for bb in b]
    elif optimiser == "adam":
        mW = [np.zeros_like(w) for w in W]
        vW = [np.zeros_like(w) for w in W]
        mb = [np.zeros_like(bb) for bb in b]
        vb = [np.zeros_like(bb) for bb in b]
    else:
        raise ValueError("Unsupported optimiser.")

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
        deltas[M] = np.array([e])
        for l in range(M, 0, -1):
            deltas[l - 1] = (W[l].T @ deltas[l]) * tp[l - 1]

        gW = [-np.outer(deltas[l], a[l]) for l in range(M + 1)]
        gb = [-deltas[l] for l in range(M + 1)]

        if optimiser == "momentum":
            for l in range(M + 1):
                vW[l] = BETA_M * vW[l] + gW[l]
                vb[l] = BETA_M * vb[l] + gb[l]
                W[l] = W[l] - mu * vW[l]
                b[l] = b[l] - mu * vb[l]
        else:
            t = n + 1
            c1 = 1 - BETA1 ** t
            c2 = 1 - BETA2 ** t
            for l in range(M + 1):
                mW[l] = BETA1 * mW[l] + (1 - BETA1) * gW[l]
                vW[l] = BETA2 * vW[l] + (1 - BETA2) * (gW[l] ** 2)
                mb[l] = BETA1 * mb[l] + (1 - BETA1) * gb[l]
                vb[l] = BETA2 * vb[l] + (1 - BETA2) * (gb[l] ** 2)
                W[l] = W[l] - mu * (mW[l] / c1) / (np.sqrt(vW[l] / c2) + EPS_A)
                b[l] = b[l] - mu * (mb[l] / c1) / (np.sqrt(vb[l] / c2) + EPS_A)

        mse[n] = 0.5 * e ** 2

    return mse


def level_and_slope(ens, n_s):
    t0, t1 = int(0.9 * n_s), int(0.8 * n_s)
    tail = 10 * np.log10(np.mean(ens[t0:]) + EPS)
    prev = 10 * np.log10(np.mean(ens[t1:t0]) + EPS)
    return tail, tail - prev


# --------------------------------------------------------------- self-test
def selftest():
    """At M = 1 the deep plain trainer must reproduce `train_mlp_plain`."""
    from mlp_synth_baselines import train_mlp_plain

    rng = np.random.RandomState(7)
    n_s, L_t, H_t = 3000, 4, 16
    X = rng.randn(n_s, L_t)
    W1t = 0.5 * rng.randn(H_t, L_t)
    b1t = 0.5 * rng.randn(H_t)
    W2t = 0.5 * rng.randn(H_t) / np.sqrt(H_t)
    d = np.tanh(X @ W1t.T + b1t) @ W2t + 1e-3 * rng.randn(n_s)

    W1 = 0.2 * rng.randn(H_t, L_t)
    b1 = np.zeros(H_t)
    W2 = 0.2 * rng.randn(H_t)
    b2 = 0.0
    init = [(W1.copy(), b1.copy()), (W2.reshape(1, H_t).copy(), np.array([b2]))]

    worst = 0.0
    for opt in ("momentum", "adam"):
        for mu in (1e-3, 1e-2):
            ref = train_mlp_plain(X, d, W1, b1, W2, b2, mu, optimiser=opt)
            got = train_mlp_deep_plain(X, d, init, mu, optimiser=opt)
            diff = float(np.max(np.abs(ref - got)))
            worst = max(worst, diff)
            print("  %-9s mu=%-8g max |diff| = %.3e" % (opt, mu, diff))
    print("selftest worst = %.3e  %s"
          % (worst, "PASS" if worst < 1e-12 else "FAIL"))
    return worst < 1e-12


# ------------------------------------------------------------------- probe
def probe():
    """Wide step-size probe at both depths, on the published data stream."""
    n_s = N
    opts = ["momentum", "adam"]
    acc = {(M, o, mu): np.zeros(n_s) for M in DEPTHS for o in opts
           for mu in PROBE_GRID}
    bad = {(M, o, mu): 0 for M in DEPTHS for o in opts for mu in PROBE_GRID}
    nlm = {(M): np.zeros(n_s) for M in DEPTHS}

    np.random.seed(0)
    t0 = time.time()
    for mc in range(PROBE_MONTE):
        X = np.random.randn(n_s, L)
        noise = np.sqrt(SIGMA) * np.random.randn(n_s)
        for M in DEPTHS:
            teacher = make_teacher(np.random, M, L, H)
            d = teacher_output(X, teacher, M) + noise
            init = make_student_init(np.random, M, L, H)
            for o in opts:
                for mu in PROBE_GRID:
                    c = train_mlp_deep_plain(X, d, init, mu, optimiser=o)
                    if np.all(np.isfinite(c)):
                        acc[(M, o, mu)] += c
                    else:
                        bad[(M, o, mu)] += 1
            # harness check: the published adaptive rule at the selected mu
            c = train_mlp_deep(X, d, init, 1e-3, ALPHA, EPS, mode="NLMS")
            if np.all(np.isfinite(c)):
                nlm[M] += c
        print("  probe run %d/%d (%.0f s)"
              % (mc + 1, PROBE_MONTE, time.time() - t0), flush=True)

    for M in DEPTHS:
        lv, sl = level_and_slope(nlm[M] / PROBE_MONTE, n_s)
        print("\nM=%d  harness check: NLMS-BP mu=1e-3  level %.2f dB  "
              "slope %+.4f" % (M, lv, sl))
        print("  %-9s %-8s %10s %9s %7s" % ("optimiser", "mu", "level dB",
                                            "slope", "nonfin"))
        for o in opts:
            for mu in PROBE_GRID:
                if bad[(M, o, mu)] == PROBE_MONTE:
                    print("  %-9s %-8g %10s %9s %7d"
                          % (o, mu, "diverged", "-", bad[(M, o, mu)]))
                    continue
                e = acc[(M, o, mu)] / (PROBE_MONTE - bad[(M, o, mu)])
                lv, sl = level_and_slope(e, n_s)
                print("  %-9s %-8g %10.2f %9.4f %7d"
                      % (o, mu, lv, sl, bad[(M, o, mu)]))
    print("\ntotal %.0f s" % (time.time() - t0))


TARGETS = [-15.0, -16.0, -17.0, -18.0, -19.0]
FAMILY_MU = 1e-3
FAMILY_RULES = ["NLMS", "NLMF", "FAST_NLMF", "FALBP"]
MATCHED_MU = {"momentum": [3e-5, 1e-4], "adam": [1e-5, 3e-5]}


def crossings(ens, n_s):
    sm = 10 * np.log10(moving_average(ens) + EPS)
    out = []
    for t in TARGETS:
        hit = sm <= t
        out.append(int(np.argmax(hit)) if hit.any() else -1)
    return out


def matched():
    """Crossing iterations at the step sizes the probe found to be flat and
    close to the level of the adaptive family, next to the family itself on the
    same runs."""
    n_s = N
    cells = [(M, r, FAMILY_MU) for M in DEPTHS for r in FAMILY_RULES]
    for M in DEPTHS:
        for o in MATCHED_MU:
            for mu in MATCHED_MU[o]:
                cells.append((M, o, mu))
    acc = {c: np.zeros(n_s) for c in cells}

    np.random.seed(0)
    t0 = time.time()
    for mc in range(PROBE_MONTE):
        X = np.random.randn(n_s, L)
        noise = np.sqrt(SIGMA) * np.random.randn(n_s)
        for M in DEPTHS:
            teacher = make_teacher(np.random, M, L, H)
            d = teacher_output(X, teacher, M) + noise
            init = make_student_init(np.random, M, L, H)
            for (cM, r, mu) in cells:
                if cM != M:
                    continue
                if r in FAMILY_RULES:
                    c = train_mlp_deep(X, d, init, mu, ALPHA, EPS, mode=r)
                else:
                    c = train_mlp_deep_plain(X, d, init, mu, optimiser=r)
                acc[(cM, r, mu)] += c
        print("  matched run %d/%d (%.0f s)"
              % (mc + 1, PROBE_MONTE, time.time() - t0), flush=True)

    head = "  ".join("%7s" % ("%ddB" % int(-t)) for t in TARGETS)
    for M in DEPTHS:
        print("\nM=%d  (%d runs, ensemble crossings)" % (M, PROBE_MONTE))
        print("  %-14s %-8s %9s %8s   %s"
              % ("rule", "mu", "level dB", "slope", head))
        for (cM, r, mu) in cells:
            if cM != M:
                continue
            e = acc[(cM, r, mu)] / PROBE_MONTE
            lv, sl = level_and_slope(e, n_s)
            cr = crossings(e, n_s)
            print("  %-14s %-8g %9.2f %8.4f   %s"
                  % (r, mu, lv, sl,
                     "  ".join("%7s" % ("-" if v < 0 else "%d" % v)
                               for v in cr)))
    print("\ntotal %.0f s" % (time.time() - t0))


def scan():
    """Step-size scan over the two optimisers on the first SCAN_MONTE runs of
    the published stream."""
    n_s = N
    cells = [(M, o, mu) for M in DEPTHS for o in OPTIMISERS
             for mu in SCAN_GRID[o]]
    acc = {c: np.zeros(n_s) for c in cells}
    good = {c: 0 for c in cells}

    np.random.seed(0)
    t0 = time.time()
    for mc in range(SCAN_MONTE):
        X = np.random.randn(n_s, L)
        noise = np.sqrt(SIGMA) * np.random.randn(n_s)
        for M in DEPTHS:
            teacher = make_teacher(np.random, M, L, H)
            d = teacher_output(X, teacher, M) + noise
            init = make_student_init(np.random, M, L, H)
            for (cM, o, mu) in cells:
                if cM != M:
                    continue
                c = train_mlp_deep_plain(X, d, init, mu, optimiser=o)
                if np.all(np.isfinite(c)):
                    acc[(cM, o, mu)] += c
                    good[(cM, o, mu)] += 1
        print("  scan run %d/%d (%.0f s)"
              % (mc + 1, SCAN_MONTE, time.time() - t0), flush=True)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / "mlp_deep_baselines_scan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "optimiser", "mu", "level_dB",
                    "slope_dB_per_10k", "n_finite", "n_runs", "N"])
        for c in cells:
            M, o, mu = c
            if good[c] == 0:
                w.writerow([M, o, mu, "diverged", "", 0, SCAN_MONTE, n_s])
                continue
            lv, sl = level_and_slope(acc[c] / good[c], n_s)
            w.writerow([M, o, mu, "%.4f" % lv, "%.4f" % sl,
                        good[c], SCAN_MONTE, n_s])
    print("wrote results/mlp_deep_baselines_scan.csv (%.0f s)"
          % (time.time() - t0))


def family_target():
    """The level the adaptive family shares at mu = 1e-3, read from the
    10-run scan of `sweep_fairness_deep.py`, which uses the same stream."""
    path = RES_DIR / "mlp_deep_fairness_scan.csv"
    lv = {M: [] for M in DEPTHS}
    with open(path) as f:
        for r in csv.DictReader(f):
            if abs(float(r["mu"]) - FAMILY_MU) > 1e-12:
                continue
            if int(r["depth"]) in lv:
                lv[int(r["depth"])].append(float(r["level_dB"]))
    return {M: float(np.mean(v)) for M, v in lv.items()}


def select_step():
    """Flat and inside the band of the family level; closest level wins."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    target = family_target()
    tab = {}
    with open(RES_DIR / "mlp_deep_baselines_scan.csv") as f:
        for r in csv.DictReader(f):
            if r["level_dB"] == "diverged":
                continue
            tab[(int(r["depth"]), r["optimiser"], float(r["mu"]))] = (
                float(r["level_dB"]), float(r["slope_dB_per_10k"]))

    chosen = {}
    with open(RES_DIR / "mlp_deep_baselines_selected.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "optimiser", "mu", "level_dB",
                    "slope_dB_per_10k", "target_dB", "gap_dB", "in_band"])
        for M in DEPTHS:
            for o in OPTIMISERS:
                cand = [(mu, tab[(M, o, mu)]) for mu in SCAN_GRID[o]
                        if (M, o, mu) in tab]
                flat = [(mu, v) for mu, v in cand if abs(v[1]) <= SLOPE_MAX]
                pool = flat if flat else cand
                best = min(pool, key=lambda t: abs(t[1][0] - target[M]))
                mu, (lv, sl) = best
                gap = lv - target[M]
                in_band = (abs(gap) <= LEVEL_BAND) and bool(flat)
                chosen[(M, o)] = mu
                w.writerow([M, o, mu, "%.4f" % lv, "%.4f" % sl,
                            "%.4f" % target[M], "%.4f" % gap,
                            "yes" if in_band else "no"])
                print("  M=%d %-9s mu=%-8g level %.2f (target %.2f, gap %+.2f)"
                      " slope %+.4f  band %s"
                      % (M, o, mu, lv, target[M], gap, sl,
                         "ok" if in_band else "OUTSIDE"))
    return chosen


def full():
    sel = {}
    with open(RES_DIR / "mlp_deep_baselines_selected.csv") as f:
        for r in csv.DictReader(f):
            sel[(int(r["depth"]), r["optimiser"])] = float(r["mu"])

    n_s = N
    steady_start = int(0.9 * n_s)
    ens = {(M, o): np.zeros(n_s) for M in DEPTHS for o in OPTIMISERS}
    rows = []
    np.random.seed(0)
    t0 = time.time()
    for mc in range(FULL_MONTE):
        X = np.random.randn(n_s, L)
        noise = np.sqrt(SIGMA) * np.random.randn(n_s)
        for M in DEPTHS:
            teacher = make_teacher(np.random, M, L, H)
            d = teacher_output(X, teacher, M) + noise
            init = make_student_init(np.random, M, L, H)
            for o in OPTIMISERS:
                mu = sel[(M, o)]
                c = train_mlp_deep_plain(X, d, init, mu, optimiser=o)
                if not np.all(np.isfinite(c)):
                    rows.append([M, o, mc, "nonfinite"] + [-1] * len(TARGETS))
                    continue
                ens[(M, o)] += c
                sm = 10 * np.log10(moving_average(c) + EPS)
                rows.append([M, o, mc,
                             "%.6f" % (10 * np.log10(
                                 np.mean(c[steady_start:]) + EPS))]
                            + [(-1 if (sm <= t).sum() == 0
                                else int(np.argmax(sm <= t))) for t in TARGETS])
        if (mc + 1) % 10 == 0 or mc + 1 == FULL_MONTE:
            dump_full(rows, ens, mc + 1)
            print("  full run %d/%d (%.0f s elapsed)"
                  % (mc + 1, FULL_MONTE, time.time() - t0), flush=True)


def dump_full(rows, ens, n_done):
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / "mlp_deep_baselines_per_run.csv", "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "rule", "run", "tail_dB"]
                   + ["iters_to_%ddB" % int(-t) for t in TARGETS])
        w.writerows(rows)
    np.savez(RES_DIR / "mlp_deep_baselines_curves.npz",
             **{"M%d_%s" % (M, o.upper()): ens[(M, o)] / n_done
                for M in DEPTHS for o in OPTIMISERS},
             n_done=n_done, N=N)


def paired(f, g):
    """Paired comparison of two per-run crossing vectors.  Crossings of 0 (the
    run is already below the target at iteration 0) and -1 (never reached)
    must be dropped, otherwise the median ratio is NaN and the win count is
    understated."""
    ok = (f > 0) & (g > 0)
    if not ok.any():
        return None
    win = int((f[ok] < g[ok]).sum())
    ratio = float(np.median(f[ok] / g[ok]))
    diff = (f - g)[ok].astype(float)
    se = (diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
    t = float(diff.mean() / se) if se == se and se > 0 else float("nan")
    return win, int(ok.sum()), ratio, float(diff.mean()), t


def analyze():
    new_rows, old_rows = [], []
    with open(RES_DIR / "mlp_deep_baselines_per_run.csv") as f:
        for r in csv.DictReader(f):
            new_rows.append(r)
    with open(RES_DIR / "mlp_deep_fairness_per_run.csv") as f:
        for r in csv.DictReader(f):
            old_rows.append(r)
    zn = np.load(RES_DIR / "mlp_deep_baselines_curves.npz")
    zo = np.load(RES_DIR / "mlp_deep_fairness_curves.npz")
    n_s = int(zn["N"])

    def ens_of(z, key):
        return z[key] if key in z.files else None

    print("ensemble level / slope / crossings (100 runs, equal steady state)")
    for M in DEPTHS:
        print("\nM=%d" % M)
        print("  %-14s %9s %8s   %s"
              % ("rule", "level dB", "slope",
                 "  ".join("%7s" % ("%ddB" % int(-t)) for t in TARGETS)))
        for key in ["M%d_NLMS" % M, "M%d_NLMF" % M, "M%d_FAST_NLMF" % M,
                    "M%d_FALBP" % M]:
            e = ens_of(zo, key)
            if e is None:
                continue
            lv, sl = level_and_slope(e, n_s)
            cr = crossings(e, n_s)
            print("  %-14s %9.2f %8.4f   %s"
                  % (key.split("_", 1)[1], lv, sl,
                     "  ".join("%7s" % ("-" if v < 0 else "%d" % v)
                               for v in cr)))
        for key in ["M%d_MOMENTUM" % M, "M%d_ADAM" % M]:
            e = ens_of(zn, key)
            if e is None:
                continue
            lv, sl = level_and_slope(e, n_s)
            cr = crossings(e, n_s)
            print("  %-14s %9.2f %8.4f   %s"
                  % (key.split("_", 1)[1], lv, sl,
                     "  ".join("%7s" % ("-" if v < 0 else "%d" % v)
                               for v in cr)))

    print("\npaired per-run crossings, Fast NLMF-BP against each optimiser")
    for M in DEPTHS:
        fast = {}
        for r in old_rows:
            if int(r["depth"]) == M and r["rule"] == "FAST_NLMF":
                fast[int(r["run"])] = r
        for o in OPTIMISERS:
            other = {}
            for r in new_rows:
                if int(r["depth"]) == M and r["rule"] == o:
                    other[int(r["run"])] = r
            runs = sorted(set(fast) & set(other))
            if not runs:
                continue
            print("\n  M=%d  Fast NLMF-BP vs %s  (%d paired runs)"
                  % (M, o, len(runs)))
            for t in TARGETS:
                col = "iters_to_%ddB" % int(-t)
                f = np.array([int(fast[k][col]) for k in runs])
                g = np.array([int(other[k][col]) for k in runs])
                p = paired(f, g)
                if p is None:
                    print("    %-8s no paired crossings" % col)
                    continue
                win, n, ratio, dm, tt = p
                print("    %-14s faster in %3d/%3d runs, median ratio %.2f,"
                      " mean diff %+8.1f (t=%+.2f)"
                      % (col, win, n, ratio, dm, tt))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    if "--probe" in sys.argv:
        probe()
        sys.exit(0)
    if "--matched" in sys.argv:
        matched()
        sys.exit(0)
    if "--scan" in sys.argv:
        scan()
        sys.exit(0)
    if "--select" in sys.argv:
        select_step()
        sys.exit(0)
    if "--full" in sys.argv:
        full()
        sys.exit(0)
    if "--analyze" in sys.argv:
        analyze()
        sys.exit(0)
    if "--all" in sys.argv:
        scan()
        select_step()
        full()
        analyze()
        sys.exit(0)
    print("nothing to do; pass --selftest, --probe, --matched, --scan,"
          " --select, --full, --analyze or --all")
