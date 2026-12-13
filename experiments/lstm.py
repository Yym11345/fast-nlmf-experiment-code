"""
lstm.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Experiment configuration

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = PROJECT_DIR / "Programmes"
RES_DIR = OUT_DIR / "results"
FILE_NAME = "ETTh1.csv"
TARGET_COL = "OT"

SEQ_LEN = 24
PRED_LEN = 1
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1

HIDDEN_DIM = 16
OUTPUT_DIM = 1
EPOCHS = 70                    
CHECKPOINT_EPOCHS = (60, 70)   # (validation-based checkpoint selection)
VAL_MILESTONES = (0, 20, 60, 70)  

# Fractional order
ALPHA = 0.95
COMMON_MU = 0.0001

MU_STANDARD_LSTM = COMMON_MU
MU_NLMS = COMMON_MU
MU_NLMF = COMMON_MU
MU_FAST_LSTM = COMMON_MU

EPS = 1e-8
INIT_SCALE = 0.1
GRAD_CLIP = 5.0

MU_B_OUTPUT = 1e-4
MU_B_GATE = 1e-4

SEED = 42
SEEDS = [42, 43, 44, 45, 46]   # five seeds, mean +/- std reported
SHUFFLE = False

MAX_TRAIN_SAMPLES = 0          # 0 = full set
MAX_TEST_SAMPLES = 0           # 0 = full set

# Four-mode comparison: STANDARD = unnormalised baseline;
# NLMS = normalised first-order;
# NLMF / FAST_NLMF: intermediate factors also take signed power (input-side order alpha_x)
MODES = ["STANDARD", "NLMS", "NLMF", "FAST_NLMF"]

SAVE_FIG = True
SHOW_FIG = False

# Utility functions
def frac_power(x, alpha):
    return np.sign(x) * (np.abs(x) ** alpha)

def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))

def clip_grad(x):
    if GRAD_CLIP is None or GRAD_CLIP <= 0:
        return x
    return np.clip(x, -GRAD_CLIP, GRAD_CLIP)

def limit_samples(arr, max_num):
    if max_num is None or max_num <= 0 or max_num >= len(arr):
        return arr

    idx = np.linspace(0, len(arr) - 1, int(max_num)).round().astype(int)
    return arr[idx]


def copy_params(p):
    return {k: v.copy() for k, v in p.items()}

# Data loading
def find_data_file():
    p = Path(DATA_DIR) / FILE_NAME
    if p.exists():
        return p

    p = Path(__file__).resolve().parent / FILE_NAME
    if p.exists():
        return p

    p = Path.cwd() / FILE_NAME
    if p.exists():
        return p

    raise FileNotFoundError(f"Data file not found: {Path(DATA_DIR) / FILE_NAME}")

def load_data():
    csv_path = find_data_file()
    df = pd.read_csv(csv_path)

    feature_cols = [
        c for c in df.columns
        if c != "date" and pd.api.types.is_numeric_dtype(df[c])
    ]

    if TARGET_COL not in feature_cols:
        raise ValueError("Target column missing or not numeric.")

    raw = df[feature_cols].astype(float).to_numpy()
    target_index = feature_cols.index(TARGET_COL)

    train_row_end = int(len(raw) * TRAIN_RATIO)

    # Only use training data statistics to avoid information leakage.
    mean = raw[:train_row_end].mean(axis=0)
    std = raw[:train_row_end].std(axis=0)
    std[std < 1e-12] = 1.0

    values_norm = (raw - mean) / std
    target_norm = values_norm[:, target_index]

    n_samples = len(raw) - SEQ_LEN - PRED_LEN + 1
    starts = np.arange(n_samples)

    train_end = int(n_samples * TRAIN_RATIO)
    val_end = int(n_samples * (TRAIN_RATIO + VAL_RATIO))

    data = {
        "csv_path": csv_path,
        "values_norm": values_norm,
        "target_norm": target_norm,
        "feature_cols": feature_cols,
        "train_starts": starts[:train_end],
        "val_starts": starts[train_end:val_end],
        "test_starts": starts[val_end:],
    }

    print("Data file:", csv_path)
    print("Input features:", len(feature_cols))
    print("Training samples:", len(data["train_starts"]))
    print("Validation samples:", len(data["val_starts"]))
    print("Test samples:", len(data["test_starts"]))

    return data

def get_sample(data, start):
    x = data["values_norm"][start:start + SEQ_LEN]

    y_pos = start + SEQ_LEN + PRED_LEN - 1
    y = np.array([data["target_norm"][y_pos]], dtype=float)

    return x, y

# Adaptive update methods
def get_mu(mode):
    if mode == "STANDARD":
        return MU_STANDARD_LSTM

    if mode == "NLMS":
        return MU_NLMS

    if mode == "NLMF":
        return MU_NLMF

    if mode == "FAST_NLMF":
        return MU_FAST_LSTM

    raise ValueError("unknown mode")

def get_update_terms(e, mode):
    if mode == "NLMS":
        alpha_x = 1.0
        delta_y = e.copy()

    elif mode == "NLMF":
        alpha_x = ALPHA
        alpha_e = 2.0 - ALPHA
        delta_y = frac_power(e, alpha_e)

    elif mode == "FAST_NLMF":
        E = float(e @ e)
        beta = 0.5 * (1.0 + E / (1.0 + E))

        alpha_x = ALPHA + 1.0 - beta
        alpha_e = 1.0 + beta - ALPHA

        delta_y = frac_power(e, alpha_e)

    else:
        raise ValueError("mode should be NLMS, NLMF or FAST_NLMF")

    return clip_grad(delta_y), alpha_x

# LSTM model
def init_lstm(input_dim, seed=0):
    rng = np.random.default_rng(seed)

    p = {
        "W_x": INIT_SCALE * rng.standard_normal(
            (4 * HIDDEN_DIM, input_dim)
        ) / np.sqrt(input_dim),

        "W_h": INIT_SCALE * rng.standard_normal(
            (4 * HIDDEN_DIM, HIDDEN_DIM)
        ) / np.sqrt(HIDDEN_DIM),

        "W_hy": INIT_SCALE * rng.standard_normal(
            (OUTPUT_DIM, HIDDEN_DIM)
        ) / np.sqrt(HIDDEN_DIM),

        "b": np.zeros(4 * HIDDEN_DIM),
        "b_y": np.zeros(OUTPUT_DIM),
    }

    p["b"][HIDDEN_DIM:2 * HIDDEN_DIM] = 1.0

    return p


def lstm_forward(p, x_seq):
    T = x_seq.shape[0]

    h = np.zeros((T + 1, HIDDEN_DIM))
    c = np.zeros((T + 1, HIDDEN_DIM))

    i_list = np.zeros((T, HIDDEN_DIM))
    f_list = np.zeros((T, HIDDEN_DIM))
    o_list = np.zeros((T, HIDDEN_DIM))
    g_list = np.zeros((T, HIDDEN_DIM))

    for t in range(T):
        z = p["W_x"] @ x_seq[t] + p["W_h"] @ h[t] + p["b"]

        zi = z[0:HIDDEN_DIM]
        zf = z[HIDDEN_DIM:2 * HIDDEN_DIM]
        zo = z[2 * HIDDEN_DIM:3 * HIDDEN_DIM]
        zg = z[3 * HIDDEN_DIM:4 * HIDDEN_DIM]

        i = sigmoid(zi)
        f = sigmoid(zf)
        o = sigmoid(zo)
        g = np.tanh(zg)

        c[t + 1] = f * c[t] + i * g
        h[t + 1] = o * np.tanh(c[t + 1])

        i_list[t] = i
        f_list[t] = f
        o_list[t] = o
        g_list[t] = g

    y = p["W_hy"] @ h[-1] + p["b_y"]

    cache = {
        "h": h,
        "c": c,
        "i": i_list,
        "f": f_list,
        "o": o_list,
        "g": g_list,
    }

    return cache, y

# Standard LSTM training step

def train_one_standard_lstm(p, x_seq, target):
    """Standard LSTM training step (normal BPTT + SGD)."""
    T = x_seq.shape[0]
    mu = get_mu("STANDARD")

    cache, y = lstm_forward(p, x_seq)

    h = cache["h"]
    c = cache["c"]
    i_list = cache["i"]
    f_list = cache["f"]
    o_list = cache["o"]
    g_list = cache["g"]

    e = target - y
    loss = float(np.mean(e * e))

    delta_y = clip_grad(e.copy())

    grad_W_hy = np.outer(delta_y, h[-1])
    grad_b_y = delta_y

    delta_z = np.zeros((T, 4 * HIDDEN_DIM))
    dh_next = p["W_hy"].T @ delta_y
    dc_next = np.zeros(HIDDEN_DIM)

    for t in range(T - 1, -1, -1):
        i = i_list[t]
        f = f_list[t]
        o = o_list[t]
        g = g_list[t]

        c_now = c[t + 1]
        c_prev = c[t]
        tanh_c = np.tanh(c_now)

        dh = dh_next
        dc = dh * o * (1.0 - tanh_c ** 2) + dc_next

        do = dh * tanh_c
        di = dc * g
        df = dc * c_prev
        dg = dc * i

        dzi = di * i * (1.0 - i)
        dzf = df * f * (1.0 - f)
        dzo = do * o * (1.0 - o)
        dzg = dg * (1.0 - g ** 2)

        dz = np.concatenate([dzi, dzf, dzo, dzg])
        dz = clip_grad(dz)
        delta_z[t] = dz

        dh_next = p["W_h"].T @ dz
        dc_next = clip_grad(dc * f)

    grad_W_x = delta_z.T @ x_seq
    grad_W_h = delta_z.T @ h[:-1]
    grad_b = delta_z.sum(axis=0)

    p["W_hy"] += mu * grad_W_hy
    p["b_y"] += mu * grad_b_y

    p["W_x"] += mu * grad_W_x
    p["W_h"] += mu * grad_W_h
    p["b"] += mu * grad_b

    return loss

# NLMS / NLMF / FAST-NLMF training step

def train_one_adaptive_lstm(p, x_seq, target, mode):
    """
    Adaptive LSTM training step.

    Modes: NLMS (fully first-order), NLMF, FAST_NLMF.
    In fractional-order modes, every intermediate first-order factor in
    BPTT (weight transports, activation derivatives, gating path
    factors) takes signed power of the input-side order alpha_x.
    """
    T = x_seq.shape[0]
    mu = get_mu(mode)
    frac = mode != "NLMS"     # NLMS stays fully first-order

    cache, y = lstm_forward(p, x_seq)

    h = cache["h"]
    c = cache["c"]
    i_list = cache["i"]
    f_list = cache["f"]
    o_list = cache["o"]
    g_list = cache["g"]

    e = target - y
    loss = float(np.mean(e * e))

    delta_y, alpha_x = get_update_terms(e, mode)

    # Output layer update terms.
    s_h = frac_power(h[-1], alpha_x)
    den_hy = float(s_h @ s_h + EPS)

    grad_W_hy = np.outer(delta_y, s_h)
    grad_b_y = delta_y

    # BPTT initialization.
    delta_z = np.zeros((T, 4 * HIDDEN_DIM))
    # Fractional mode: weight transport from output to hidden layer takes
    # signed power of input-side order alpha_x.
    W_hy_t = frac_power(p["W_hy"], alpha_x) if frac else p["W_hy"]
    dh_next = W_hy_t.T @ delta_y
    dc_next = np.zeros(HIDDEN_DIM)

    # Backpropagation through time.
    for t in range(T - 1, -1, -1):
        i = i_list[t]
        f = f_list[t]
        o = o_list[t]
        g = g_list[t]

        c_now = c[t + 1]
        c_prev = c[t]
        tanh_c = np.tanh(c_now)

        dh = dh_next
        if frac:
            # Gating path factors and tanh'(c) take signed power of
            # input-side order alpha_x.
            dc = dh * frac_power(o, alpha_x) * (1.0 - tanh_c ** 2) ** alpha_x + dc_next
            do = dh * frac_power(tanh_c, alpha_x)
            di = dc * frac_power(g, alpha_x)
            df = dc * frac_power(c_prev, alpha_x)
            dg = dc * frac_power(i, alpha_x)
            # Activation derivatives of all four gate/candidate blocks
            # take alpha_x order (all non-negative).
            dzi = di * (i * (1.0 - i)) ** alpha_x
            dzf = df * (f * (1.0 - f)) ** alpha_x
            dzo = do * (o * (1.0 - o)) ** alpha_x
            dzg = dg * (1.0 - g ** 2) ** alpha_x
        else:
            dc = dh * o * (1.0 - tanh_c ** 2) + dc_next
            do = dh * tanh_c
            di = dc * g
            df = dc * c_prev
            dg = dc * i
            dzi = di * i * (1.0 - i)
            dzf = df * f * (1.0 - f)
            dzo = do * o * (1.0 - o)
            dzg = dg * (1.0 - g ** 2)

        dz = np.concatenate([dzi, dzf, dzo, dzg])
        dz = clip_grad(dz)
        delta_z[t] = dz

        # Fractional mode: time-direction weight transport and forget-gate
        # transport take signed power of the input-side order.
        W_h_t = frac_power(p["W_h"], alpha_x) if frac else p["W_h"]
        dh_next = W_h_t.T @ dz
        f_t = frac_power(f, alpha_x) if frac else f
        dc_next = clip_grad(dc * f_t)

    # Fractional transform for input and previous hidden states.
    S_x = frac_power(x_seq, alpha_x)
    S_h_prev = frac_power(h[:-1], alpha_x)

    # Per-time-step NLMS-style normalisation before aggregating across time.
    den_x = (S_x * S_x).sum(axis=1, keepdims=True) + EPS
    den_h = (S_h_prev * S_h_prev).sum(axis=1, keepdims=True) + EPS
    grad_W_x = (delta_z[:, :, None] * S_x[:, None, :] / den_x[:, None, :]).sum(axis=0)
    grad_W_h = (delta_z[:, :, None] * S_h_prev[:, None, :] / den_h[:, None, :]).sum(axis=0)
    grad_b = delta_z.sum(axis=0)

    p["W_hy"] += mu * grad_W_hy / den_hy
    p["b_y"]  += MU_B_OUTPUT * grad_b_y

    p["W_x"]  += mu * grad_W_x
    p["W_h"]  += mu * grad_W_h
    p["b"]    += MU_B_GATE * grad_b

    return loss


# Training, evaluation, and plotting

def lstm_predict(p, x_seq):
    _, y = lstm_forward(p, x_seq)
    return float(y[0])


def test_model(p, data):
    test_starts = limit_samples(data["test_starts"], MAX_TEST_SAMPLES)

    y_true = []
    y_pred = []

    for start in test_starts:
        x, y = get_sample(data, int(start))
        y_true.append(float(y[0]))
        y_pred.append(lstm_predict(p, x))

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    err = y_true - y_pred

    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))

    return mse, rmse, mae


def val_model(p, data):
    val_starts = limit_samples(data["val_starts"], MAX_TEST_SAMPLES)

    y_true = []
    y_pred = []

    for start in val_starts:
        x, y = get_sample(data, int(start))
        y_true.append(float(y[0]))
        y_pred.append(lstm_predict(p, x))

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    err = y_true - y_pred

    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))

    return mse, rmse, mae


def train_model(data, init_params, mode):
    """
    Train one algorithm (all modes share the same initial parameters).
    Section 5.4 protocol: epoch 0 (before any parameter update) evaluates
    validation first; then every epoch end evaluates validation;
    parameter snapshots are saved at CHECKPOINT_EPOCHS for test-set
    evaluation (Table 4).
    """
    p = copy_params(init_params)

    train_starts = limit_samples(data["train_starts"], MAX_TRAIN_SAMPLES)

    losses = []
    epoch_losses = []
    val_epoch_curve = []
    snapshots = {}

    rng = np.random.default_rng(SEED)

    # Epoch 0: validation MSE before any parameter update; the four modes
    # share the same initial weights, so the four validation curves share
    # the same starting point (paper Fig. 5b).
    val_mse0, _, _ = val_model(p, data)
    val_epoch_curve.append(val_mse0)
    print(f"LSTM-{mode}: Epoch 0/{EPOCHS} (before training), "
          f"Validation MSE={val_mse0:.6f}")

    for ep in range(1, EPOCHS + 1):
        idx = train_starts.copy()

        if SHUFFLE:
            rng.shuffle(idx)

        for start in idx:
            x, y = get_sample(data, int(start))

            if mode == "STANDARD":
                loss = train_one_standard_lstm(p, x, y)
            else:
                loss = train_one_adaptive_lstm(p, x, y, mode)

            losses.append(loss)

        train_loss = float(np.mean(losses[-len(idx):]))
        epoch_losses.append(train_loss)

        val_mse, val_rmse, val_mae = val_model(p, data)
        val_epoch_curve.append(val_mse)

        if ep in CHECKPOINT_EPOCHS:
            snapshots[ep] = copy_params(p)

        print(
            f"LSTM-{mode}: Epoch {ep}/{EPOCHS}, "
            f"Train loss={train_loss:.6f}, "
            f"Validation MSE={val_mse:.6f}, "
            f"RMSE={val_rmse:.6f}, "
            f"MAE={val_mae:.6f}"
        )

    assert np.all(np.isfinite(losses)), f"{mode} training loss contains NaN/Inf!"

    return epoch_losses, val_epoch_curve, snapshots

def save_and_show(name):
    if SAVE_FIG:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        # dpi=300 with a 7.5 in canvas: printed at 0.72 scale this keeps the
        # in-figure text at 7.2-7.9 pt, above the Elsevier 6 pt floor.
        plt.savefig(FIG_DIR / name, dpi=300, bbox_inches="tight")
        print("Saved:", FIG_DIR / name)

    if SHOW_FIG:
        plt.show()


def get_label_map():
    return {
        "STANDARD": "LSTM-Standard",
        "NLMS": "LSTM-NLMS",
        "NLMF": "LSTM-NLMF",
        "FAST_NLMF": "LSTM-Fast NLMF",
    }


def plot_training_loss_curves(loss_dict):
    """Diagnostic plot of epoch-mean training loss (x-axis Epoch 1..EPOCHS)."""
    plt.figure(figsize=(7.5, 4.5))

    label_map = get_label_map()
    n_seeds = 1

    for mode in MODES:
        stacked = np.vstack([np.asarray(l, dtype=float) for l in loss_dict[mode]])
        n_seeds = stacked.shape[0]
        mean = stacked.mean(axis=0)
        epochs = np.arange(1, len(mean) + 1)
        line, = plt.plot(epochs, mean, linewidth=1.8, label=label_map[mode])
        if n_seeds > 1:
            std = stacked.std(axis=0)
            plt.fill_between(
                epochs, mean - std, mean + std,
                color=line.get_color(), alpha=0.2,
            )

    plt.xlabel("Epoch")
    plt.ylabel("Training loss (MSE, epoch mean)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_and_show("lstm_loss.png")


def plot_val_mse_curves(val_curve_dict):
    """Diagnostic plot of validation MSE (x-axis Epoch 0..EPOCHS, 0 = before any parameter update)."""
    plt.figure(figsize=(7.5, 4.5))

    label_map = get_label_map()
    n_seeds = 1

    for mode in MODES:
        stacked = np.vstack(
            [np.asarray(c, dtype=float) for c in val_curve_dict[mode]]
        )
        n_seeds = stacked.shape[0]
        mean = stacked.mean(axis=0)
        epochs = np.arange(0, len(mean))
        line, = plt.plot(
            epochs, mean, marker="o", markersize=3,
            linewidth=1.8, label=label_map[mode],
        )
        if n_seeds > 1:
            std = stacked.std(axis=0)
            plt.fill_between(
                epochs, mean - std, mean + std,
                color=line.get_color(), alpha=0.2,
            )

    plt.xlabel("Epoch (0 = before training)")
    plt.ylabel("Validation MSE (ETTh1)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_and_show("lstm_val.png")


def selftest_alpha1_identity(data):
    """At alpha=1, signed power degenerates to identity, so NLMF must exactly match NLMS."""
    global ALPHA
    saved = ALPHA
    ALPHA = 1.0
    try:
        x, y = get_sample(data, int(data["train_starts"][0]))
        p0 = init_lstm(len(data["feature_cols"]), seed=0)
        pa = copy_params(p0)
        pb = copy_params(p0)
        train_one_adaptive_lstm(pa, x, y, "NLMF")
        train_one_adaptive_lstm(pb, x, y, "NLMS")
        for k in pa:
            assert np.allclose(pa[k], pb[k]), f"alpha=1: parameter {k} mismatch!"
        print("[selftest] alpha=1: NLMF == NLMS  [OK]")
    finally:
        ALPHA = saved


# Main program

def table4_summary(validation, tests, seeds):
    """Select checkpoints by validation MSE separately for each method and seed."""
    rows = []
    for mode in MODES:
        epochs, scores = [], []
        for i, _ in enumerate(seeds):
            target = validation["NLMS"][i][EPOCHS]
            curve = np.asarray(validation[mode][i])
            if not np.isfinite(target) or not np.isfinite(curve).all():
                raise ValueError("Invalid validation MSE")
            hits = np.flatnonzero(curve <= target)
            if hits.size:
                epochs.append(int(hits[0]))
            checkpoint = min(CHECKPOINT_EPOCHS, key=lambda ep: curve[ep])
            mse, _, mae = tests[mode][i][checkpoint]
            scores.append((mse, mae))
        values = np.asarray(scores) * 1000
        mean = values.mean(axis=0)
        sd = values.std(axis=0, ddof=1 if len(seeds) > 1 else 0)
        rows.append(dict(method=mode, seeds=len(seeds), attained=len(epochs),
                         median_epoch=np.median(epochs) if epochs else None,
                         min_epoch=min(epochs, default=None), max_epoch=max(epochs, default=None),
                         mse_x1000=mean[0], mse_sd_x1000=sd[0],
                         mae_x1000=mean[1], mae_sd_x1000=sd[1]))
    return rows


def main():
    data = load_data()
    selftest_alpha1_identity(data)

    input_dim = len(data["feature_cols"])

    seeds_to_run = SEEDS if SEEDS else [SEED]
    print(f"\nFormal experiment (Section 5.4 protocol): {len(seeds_to_run)} seed(s) "
          f"{seeds_to_run} x {len(MODES)} mode(s): {MODES}")
    print(f"(EPOCHS={EPOCHS}, epoch 0 validation + checkpoints {CHECKPOINT_EPOCHS} test, "
          f"full training/test samples)")

    loss_dict = {mode: [] for mode in MODES}       # epoch-mean training loss
    val_curve_dict = {mode: [] for mode in MODES}  # includes epoch 0
    test_results = {mode: [] for mode in MODES}    # list of {ep: (mse, rmse, mae)}

    for seed in seeds_to_run:
        print(f"\n========== Seed {seed} ==========")

        base_params = init_lstm(input_dim, seed)

        for mode in MODES:
            print(f"\nStart training LSTM-{mode}")
            epoch_losses, val_curve, snapshots = train_model(
                data, base_params, mode
            )

            loss_dict[mode].append(epoch_losses)
            val_curve_dict[mode].append(val_curve)

            ckpt = {}
            for ep in CHECKPOINT_EPOCHS:
                if ep not in snapshots:
                    continue
                mse, rmse, mae = test_model(snapshots[ep], data)
                ckpt[ep] = (mse, rmse, mae)
                print(f"  Epoch {ep} checkpoint: Test MSE={mse:.6f}  "
                      f"RMSE={rmse:.6f}  MAE={mae:.6f}")
            test_results[mode].append(ckpt)

    # ---------- Per-seed detail CSV (checkpoint test metrics) ----------
    per_seed_rows = []
    for seed_idx, seed in enumerate(seeds_to_run):
        for mode in MODES:
            ckpt = test_results[mode][seed_idx]
            row = {
                "seed": seed,
                "mode": mode,
                "alpha": None if mode == "STANDARD" else ALPHA,
                "mu": get_mu(mode),
            }
            for ep in CHECKPOINT_EPOCHS:
                if ep in ckpt:
                    mse, rmse, mae = ckpt[ep]
                    row[f"test_mse_ep{ep}"] = mse
                    row[f"test_rmse_ep{ep}"] = rmse
                    row[f"test_mae_ep{ep}"] = mae
            per_seed_rows.append(row)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_seed_rows).to_csv(
        RES_DIR / "lstm_results_per_seed.csv", index=False, encoding="utf-8-sig"
    )

    # Table 4 uses validation selection, independently of the fixed-epoch diagnostics.
    selected = table4_summary(val_curve_dict, test_results, seeds_to_run)
    pd.DataFrame(selected).to_csv(RES_DIR / "table4.csv", index=False, encoding="utf-8-sig")

    # ---------- Diagnostic summary for each fixed checkpoint ----------
    summary_rows = []
    for mode in MODES:
        val_mean = np.vstack(
            [np.asarray(c, dtype=float) for c in val_curve_dict[mode]]
        ).mean(axis=0)
        best_ep = int(np.argmin(val_mean))

        row = {
            "mode": mode,
            "n_seeds": len(seeds_to_run),
            "alpha": None if mode == "STANDARD" else ALPHA,
            "mu": get_mu(mode),
        }
        for ep in VAL_MILESTONES:
            if ep < len(val_mean):
                row[f"val_mse_ep{ep}"] = val_mean[ep]
        row["val_mse_best"] = float(val_mean[best_ep])
        row["val_best_epoch"] = best_ep
        for ep in CHECKPOINT_EPOCHS:
            vals = [test_results[mode][s][ep]
                    for s in range(len(seeds_to_run))
                    if ep in test_results[mode][s]]
            if vals:
                arr = np.array(vals)
                ddof = 1 if len(arr) > 1 else 0
                for j, key in enumerate(("mse", "rmse", "mae")):
                    row[f"test_{key}_ep{ep}"] = arr[:, j].mean()
                    row[f"test_{key}_ep{ep}_std"] = arr[:, j].std(ddof=ddof)
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        RES_DIR / "lstm_summary.csv", index=False, encoding="utf-8-sig"
    )

    # ---------- Training curves and validation curves for Figure 5b ----------
    n_ep = len(loss_dict[MODES[0]][0])
    loss_out = {"epoch": np.arange(1, n_ep + 1)}
    val_out = {"epoch": np.arange(0, n_ep + 1)}
    for mode in MODES:
        loss_stack = np.vstack(loss_dict[mode])
        val_stack = np.vstack(val_curve_dict[mode])
        loss_out[mode] = loss_stack.mean(axis=0)
        loss_out[f"{mode}_std"] = loss_stack.std(axis=0, ddof=1 if len(loss_stack) > 1 else 0)
        val_out[mode] = val_stack.mean(axis=0)
        val_out[f"{mode}_std"] = val_stack.std(axis=0, ddof=1 if len(val_stack) > 1 else 0)
    pd.DataFrame(loss_out).to_csv(
        RES_DIR / "lstm_train_loss_curve.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(val_out).to_csv(
        RES_DIR / "lstm_val_curve.csv", index=False, encoding="utf-8-sig"
    )

    # ---------- Diagnostic metrics at individual checkpoints ----------
    ep60, ep70 = CHECKPOINT_EPOCHS[0], CHECKPOINT_EPOCHS[-1]
    print("\n" + "=" * 92)
    print(f"ETTh1 fixed-checkpoint diagnostics "
          f"({len(seeds_to_run)} seeds {seeds_to_run}, {EPOCHS} epochs, mean ± std)")
    print("=" * 92)
    print(f"{'Method':18s} {f'MSE{ep60}':>20s} {f'MSE{ep70}':>20s} "
          f"{f'RMSE{ep70}':>20s} {f'MAE{ep70}':>20s}")
    label_map = get_label_map()
    for mode in MODES:
        ckpts = [test_results[mode][s] for s in range(len(seeds_to_run))]

        def col(ep, k):
            vals = [c[ep][k] for c in ckpts if ep in c]
            if not vals:
                return float("nan"), float("nan")
            arr = np.asarray(vals, dtype=float)
            return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

        cells = []
        for ep, k in ((ep60, 0), (ep70, 0), (ep70, 1), (ep70, 2)):
            mu_, sd_ = col(ep, k)
            cells.append(f"{mu_:.4f} ± {sd_:.4f}")
        print(f"{label_map[mode]:18s} {cells[0]:>20s} {cells[1]:>20s} "
              f"{cells[2]:>20s} {cells[3]:>20s}")

    print("\nSaved:", RES_DIR / "lstm_results_per_seed.csv")
    print("Saved:", RES_DIR / "lstm_summary.csv")
    print("Saved:", RES_DIR / "lstm_train_loss_curve.csv")
    print("Saved:", RES_DIR / "lstm_val_curve.csv")

    plot_training_loss_curves(loss_dict)
    plot_val_mse_curves(val_curve_dict)


if __name__ == "__main__":
    main()
