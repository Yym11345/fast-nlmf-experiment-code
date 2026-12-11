"""
sweep_falbp_plain.py

The fractional-order gradient rule of [33] (Wang et al., 2017) *as published*:
the Caputo fractional gradient of the quadratic error is applied at the root
node (the output error), the backward chain to the intermediate and leaf nodes
is integer order, the update is plain backpropagation without the per-layer
energy normalisation of the present article, and the step size is its own.

The step size is selected with the criterion already used for momentum and
Adam in the deep-MLP comparison: the rule must be flat over the final 10 % of
the run and must settle inside a band around the level of the adaptive family
at its published step size; the candidate whose level is closest to that band
wins.  The data streams are the published ones (same seeds, same draw order),
so every run is paired with the corresponding run of the rules in the tables.

Usage:
    python sweep_falbp_plain.py --task linear --scan
    python sweep_falbp_plain.py --task linear --full
    python sweep_falbp_plain.py --task mlp --scan
    python sweep_falbp_plain.py --task mlp --full
    python sweep_falbp_plain.py --task deep --scan
    python sweep_falbp_plain.py --task deep --full
"""
import sys
import time
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from falbp import (train_linear_falbp_plain, train_mlp_falbp_plain,
                   train_mlp_deep_falbp_plain)
from mlp_deep_synth import (make_teacher, make_student_init, teacher_output,
                            moving_average)
from mlp_deep_synth import RES_DIR

ALPHA = 0.95                    # the order reported for the embedded rule
LEVEL_BAND = 0.35               # dB, the width of the matched band
SLOPE_MAX = 0.1                 # dB per 1e4 iterations across the final 10 %
SCAN_MONTE = 10                 # runs used for the step-size scan
CHECKPOINT = 10                 # runs between incremental dumps
EPS_LOG = 1e-12

# ---- per-task protocol (the published ones) ----
LIN = dict(L=4, N=100000, SIGMA=1e-5, EPS=1e-12, MONTE=500,
            TARGETS=[-30.0, -35.0, -40.0, -45.0, -48.0],
            GRID=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
MLP = dict(N=100000, MONTE=300, TARGETS=[-15.0, -20.0, -22.0, -24.0],
            GRID=[1e-6, 3e-6, 1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3])
DEEP = dict(L=4, H=16, N=50000, SIGMA=1e-5, EPS=1e-6, MONTE=100,
             DEPTHS=[2, 3], TARGETS=[-15.0, -16.0, -17.0, -18.0],
             GRID=[1e-6, 3e-6, 1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3])


def moving_average(x, window=500):
    pad = window // 2
    xp = np.pad(x, (pad, window - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(window) / window, mode="valid")


def level_slope(ens, n):
    t0, t1 = int(0.9 * n), int(0.8 * n)
    tail = 10 * np.log10(np.mean(ens[t0:]) + EPS_LOG)
    prev = 10 * np.log10(np.mean(ens[t1:t0]) + EPS_LOG)
    return tail, tail - prev


def crossings(ens, n, targets, dbfirst=False):
    """Crossing iterations.

    The linear experiment smooths the dB curve, the two network experiments
    smooth the MSE curve; that is the convention of the published tables.
    """
    if dbfirst:
        sm = moving_average(10 * np.log10(ens + EPS_LOG))
    else:
        sm = 10 * np.log10(moving_average(ens) + EPS_LOG)
    out = []
    for t in targets:
        hit = sm <= t
        out.append(int(np.argmax(hit)) if hit.any() else -1)
    return out


DB_FIRST = {"linear": True, "mlp": False, "deep": False}


# ------------------------------------------------------------------ streams
# The draw order is the published one, so that the runs are paired with the
# runs of the rules already in the tables.
def linear_stream():
    L, N, S = LIN["L"], LIN["N"], LIN["SIGMA"]
    w_true = 2 * np.random.randn(L)
    X = np.random.randn(N, L)
    d = X @ w_true + np.sqrt(S) * np.random.randn(N)
    w_init = 10 * np.random.randn(L)
    return X, d, w_init


def mlp_stream(mc):
    import mlp_synth_baselines as M
    rng = np.random.RandomState(mc)
    return M.make_run(rng, MLP["N"])


def deep_stream():
    L, N, H, S = DEEP["L"], DEEP["N"], DEEP["H"], DEEP["SIGMA"]
    X = np.random.randn(N, L)
    noise = np.sqrt(S) * np.random.randn(N)
    out = {}
    for M_ in DEEP["DEPTHS"]:
        teacher = make_teacher(np.random, M_, L, H)
        d = teacher_output(X, teacher, M_) + noise
        init = make_student_init(np.random, M_, L, H)
        out[M_] = (d, init)
    return X, out


# ------------------------------------------------------------------- family
def family_target(task):
    """The level the adaptive family shares, read from the published runs."""
    if task == "linear":
        z = np.load(RES_DIR / "fairness_linear_curves.npz")
        lv = [10 * np.log10(np.mean(z[k][int(0.9 * LIN["N"]):]) + EPS_LOG)
              for k in ("NLMS", "NLMF", "FAST_NLMF", "FALBP")]
        return {task: float(np.mean(lv))}
    if task == "mlp":
        z = np.load(RES_DIR / "mu1e3_falbp_curves.npz")
        n = MLP["N"]
        lv = [10 * np.log10(np.mean(z[k][int(0.9 * n):]) + EPS_LOG)
              for k in ("NLMS", "NLMF", "FAST_NLMF", "FALBP")]
        return {task: float(np.mean(lv))}
    out = {}
    with open(RES_DIR / "mlp_deep_fairness_scan.csv") as f:
        for r in csv.DictReader(f):
            if abs(float(r["mu"]) - 1e-3) > 1e-12:
                continue
            out.setdefault(int(r["depth"]), []).append(float(r["level_dB"]))
    return {M_: float(np.mean(v)) for M_, v in out.items()}


# --------------------------------------------------------------------- keys
def keys_of(task):
    return [task] if task in ("linear", "mlp") else list(DEEP["DEPTHS"])


def run_one(task, key, mu, stream):
    if task == "linear":
        X, d, w_init = stream
        return train_linear_falbp_plain(X, d, w_init, mu, ALPHA, LIN["EPS"])
    if task == "mlp":
        X, d, W1, b1, W2, b2 = stream
        return train_mlp_falbp_plain(X, d, W1, b1, W2, b2, mu, ALPHA, 1e-6)
    X, per_depth = stream
    d, init = per_depth[key]
    return train_mlp_deep_falbp_plain(X, d, init, mu, ALPHA, DEEP["EPS"])


# --------------------------------------------------------------------- scan
def scan(task):
    cfg = {"linear": LIN, "mlp": MLP, "deep": DEEP}[task]
    grid = cfg["GRID"]
    n = cfg["N"]
    acc = {(key, mu): np.zeros(n) for key in keys_of(task) for mu in grid}
    np.random.seed(0)
    t0 = time.time()
    for mc in range(SCAN_MONTE):
        if task == "deep":
            stream = deep_stream()
            for key in keys_of(task):
                for mu in grid:
                    c = run_one(task, key, mu, stream)
                    acc[(key, mu)] += c
        else:
            stream = linear_stream() if task == "linear" else mlp_stream(mc)
            for mu in grid:
                c = run_one(task, task, mu, stream)
                acc[(task, mu)] += c
        print("  scan run %d/%d (%.0f s)" % (mc + 1, SCAN_MONTE,
                                             time.time() - t0), flush=True)

    target = family_target(task)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / ("falbp_plain_%s_scan.csv" % task), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "mu", "level_dB", "slope_dB_per_10k",
                    "n_runs", "N"])
        for key in keys_of(task):
            for mu in grid:
                c = acc[(key, mu)] / SCAN_MONTE
                lv, sl = level_slope(c, n)
                w.writerow([key, mu, "%.4f" % lv, "%.4f" % sl, SCAN_MONTE, n])
                print("  %-6s mu %-8g level %8.4f  slope %+8.4f"
                      % (key, mu, lv, sl))

    with open(RES_DIR / ("falbp_plain_%s_selected.csv" % task), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "mu", "level_dB", "slope_dB_per_10k",
                    "target_dB", "gap_dB", "in_band"])
        for key in keys_of(task):
            best = None
            for mu in grid:
                c = acc[(key, mu)] / SCAN_MONTE
                lv, sl = level_slope(c, n)
                flat = abs(sl) <= SLOPE_MAX
                cand = (mu, lv, sl, flat)
                if best is None:
                    best = cand
                else:
                    # flat candidates first, then the one closest to the
                    # family level
                    if (cand[3], -abs(cand[1] - target[key])) > \
                       (best[3], -abs(best[1] - target[key])):
                        best = cand
            mu, lv, sl, flat = best
            gap = lv - target[key]
            w.writerow([key, mu, "%.4f" % lv, "%.4f" % sl,
                        "%.4f" % target[key], "%.4f" % gap,
                        "yes" if (abs(gap) <= LEVEL_BAND and flat) else "no"])
            print("  SELECT %-6s mu %-8g level %.4f (target %.4f, gap %+.4f)"
                  "  slope %+.4f  flat %s"
                  % (key, mu, lv, target[key], gap, sl, flat))


# --------------------------------------------------------------------- full
def full(task):
    cfg = {"linear": LIN, "mlp": MLP, "deep": DEEP}[task]
    n = cfg["N"]
    targets = cfg["TARGETS"]
    sel = {}
    with open(RES_DIR / ("falbp_plain_%s_selected.csv" % task)) as f:
        for r in csv.DictReader(f):
            sel[r["depth"]] = float(r["mu"])
    if "--mu" in sys.argv:
        mu_override = float(sys.argv[sys.argv.index("--mu") + 1])
        sel = {k: mu_override for k in sel}
        print("  step size overridden: mu=%g for every depth" % mu_override)

    ens = {}
    rows = []
    np.random.seed(0)
    t0 = time.time()
    for mc in range(cfg["MONTE"]):
        if task == "deep":
            stream = deep_stream()
            for key in keys_of(task):
                c = run_one(task, key, sel[str(key)], stream)
                if not np.all(np.isfinite(c)):
                    rows.append([key, mc, "nonfinite"] + [""] * len(targets))
                    continue
                tag = "M%d" % key
                ens[tag] = ens.get(tag, np.zeros(n)) + c
                cr = crossings(c, n, targets, DB_FIRST[task])
                rows.append([key, mc,
                             "%.6f" % (10 * np.log10(
                                 np.mean(c[int(0.9 * n):]) + EPS_LOG))] + cr)
        else:
            stream = linear_stream() if task == "linear" else mlp_stream(mc)
            c = run_one(task, task, sel[task], stream)
            if not np.all(np.isfinite(c)):
                rows.append([task, mc, "nonfinite"] + [""] * len(targets))
            else:
                ens[task] = ens.get(task, np.zeros(n)) + c
                cr = crossings(c, n, targets, DB_FIRST[task])
                rows.append([task, mc,
                             "%.6f" % (10 * np.log10(
                                 np.mean(c[int(0.9 * n):]) + EPS_LOG))] + cr)
        if (mc + 1) % CHECKPOINT == 0 or mc + 1 == cfg["MONTE"]:
            dump(task, rows, ens, mc + 1, cfg)
            print("  full run %d/%d (%.0f s elapsed)"
                  % (mc + 1, cfg["MONTE"], time.time() - t0), flush=True)

    print()
    for key, e in ens.items():
        c = e / cfg["MONTE"]
        lv, sl = level_slope(c, n)
        cr = crossings(c, n, targets, DB_FIRST[task])
        print("  %-8s level %8.4f dB  slope %+7.4f  crossings %s"
              % (key, lv, sl, cr))


def dump(task, rows, ens, n_done, cfg):
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / ("falbp_plain_%s_per_run.csv" % task), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "run", "tail_dB"]
                   + ["iters_to_%ddB" % int(-t) for t in cfg["TARGETS"]])
        w.writerows(rows)
    np.savez(RES_DIR / ("falbp_plain_%s_curves.npz" % task),
             **{k: v / n_done for k, v in ens.items()},
             n_done=n_done, N=cfg["N"], alpha=ALPHA)


if __name__ == "__main__":
    task = "linear"
    if "--task" in sys.argv:
        task = sys.argv[sys.argv.index("--task") + 1]
    mode = "scan" if "--scan" in sys.argv else "full"
    print("task=%s mode=%s alpha=%g" % (task, mode, ALPHA))
    if mode == "scan":
        scan(task)
    else:
        full(task)
