"""
mlp_deep_synth.py

会议实验（多层 MLP，M 个隐层，M 可配）。
Teacher-student 合成数据，对比 NLMS-BP / NLMF-BP / Fast NLMF-BP，
链式规则为期刊论文 Sec. III 的 uniform-order signed-power 构造，
多层递归按 Sec. III-H：(ml-delta-term) / (ml-delta-M) / (ml-delta-l)。

协议与期刊 Sec. V-C 对齐：
  L=4 输入，每个隐层 H=16，tanh，单神经元线性输出；
  教师权重 std=0.5（输出层再除 sqrt(H)），输出偏置 0；
  学生初始化 std=0.2，偏置 0；
  N=100000，噪声方差 1e-5，mu=1e-4（所有层、所有模式共享），
  alpha=0.95（NLMF / FAST_NLMF），eps=1e-6，monte=300
  （与 intermediate_sp/mlp_synth.py 的用户设定一致）。

所有 delta 均由 pre-update 权重计算（严格在线，输出层先行与之等价）。

用法：
  python mlp_deep_synth.py smoke   # 烟雾测试 N=5000, monte=2
  python mlp_deep_synth.py         # 全量运行
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR.parent / "Programmes"
RES_DIR = OUT_DIR / "results"


# ---------------- helpers ----------------
def frac_power(x, alpha):
    """signed power: sign(x) * |x|^alpha"""
    return np.sign(x) * (np.abs(x) ** alpha)


def moving_average(x, window_size=500):
    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left
    x_pad = np.pad(x, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window_size) / window_size
    return np.convolve(x_pad, kernel, mode="valid")


def make_teacher(rng, M, L, H, scale=0.5):
    """教师参数 [(W1,b1),...,(WM,bM),(w,b)]；W_l: (H,H_{l-1})，w: (1,H)。"""
    params = []
    for l in range(M):
        in_dim = L if l == 0 else H
        params.append((scale * rng.randn(H, in_dim),
                       scale * rng.randn(H)))
    params.append((scale * rng.randn(1, H) / np.sqrt(H),
                   np.zeros(1)))
    return params


def make_student_init(rng, M, L, H, scale=0.2):
    """学生初始化：权重 std=scale，偏置 0，形状同教师。"""
    params = []
    for l in range(M):
        in_dim = L if l == 0 else H
        params.append((scale * rng.randn(H, in_dim),
                       np.zeros(H)))
    params.append((scale * rng.randn(1, H) / np.sqrt(H),
                   np.zeros(1)))
    return params


def teacher_output(X, params, M):
    """批量前向，X: (N, L) -> d: (N,)"""
    a = X
    for l in range(M):
        W, b = params[l]
        a = np.tanh(a @ W.T + b)
    W, b = params[M]
    return (a @ W.T + b)[:, 0]


# ---------------- core trainer ----------------
def train_mlp_deep(X, d, init_params, mu, alpha, eps, mode="NLMS"):
    """
    M 隐层 MLP 的 BP 型自适应训练。
    mode: "NLMS" 全一阶；"NLMF" 固定阶 alpha；"FAST_NLMF" 动态阶。
    分数阶模式按 uniform-order signed-power 规则：终端误差取 alpha_e
    （动态时 alpha_e=1+beta-alpha），所有中间因子（权重传输、tanh 导数）
    与局部输入取输入侧阶 alpha_x（NLMF 时 =alpha，FAST 时 =alpha+1-beta）。
    """
    N = X.shape[0]
    M = len(init_params) - 1          # 隐层数；params[M] 为输出层
    W = [p[0].copy() for p in init_params]
    b = [p[1].copy() for p in init_params]

    mse = np.zeros(N)

    for n in range(N):
        # ---- 前向（缓存各层激活与 tanh'）----
        a = [X[n]]                    # a[0]=x, a[l] = 第 l 隐层输出
        tp = []                       # tp[l] = 1 - a[l+1]^2
        for l in range(M):
            v = W[l] @ a[l] + b[l]
            a_l = np.tanh(v)
            a.append(a_l)
            tp.append(1.0 - a_l ** 2)
        y = float((W[M] @ a[M] + b[M])[0])
        e = d[n] - y

        # ---- 指数对 (q_e, q_x)，q_e + q_x = 2 ----
        if mode == "NLMS":
            q_x = q_e = 1.0
        elif mode == "NLMF":
            q_x = alpha
            q_e = 2.0 - alpha
        elif mode == "FAST_NLMF":
            beta = 0.5 * (1.0 + e ** 2 / (1.0 + e ** 2))
            q_x = alpha + 1.0 - beta
            q_e = 1.0 + beta - alpha
        elif mode == "FALBP":
            # Case-4 fractional gradient of [33]: the fractional order is
            # applied to the loss only, while the backward chain towards the
            # intermediate and leaf nodes and the local inputs stay integer
            # order.  At alpha = 1 this is NLMS.
            q_x = 1.0
            q_e = 2.0 - alpha
        else:
            raise ValueError("Unsupported mode.")

        # ---- 终端信号 + 后向递归 ----
        # deltas[l] = δ_{l+1}，l = 0..M；deltas[M] = δ_{M+1}（标量终端）
        # δ_l = (fp(W_{l+1}, q_x))^T δ_{l+1} ⊙ (1 - a_l^2)^q_x
        deltas = [None] * (M + 1)
        deltas[M] = frac_power(np.array([e]), q_e)
        for l in range(M, 0, -1):
            transport = frac_power(W[l], q_x).T @ deltas[l]
            deltas[l - 1] = transport * (tp[l - 1] ** q_x)

        # ---- 逐层归一化更新（全部用 pre-update 权重）----
        for l in range(M + 1):
            s = frac_power(a[l], q_x)
            eta = float(s @ s) + eps
            W[l] = W[l] + mu * np.outer(deltas[l], s) / eta
            b[l] = b[l] + mu * deltas[l]

        # 瞬时代价 J_n = (1/2) e_n^2
        mse[n] = 0.5 * e ** 2

    return mse


# ---------------- self-test ----------------
def selftest_identity():
    """alpha=1 时 signed power 退化为恒等：NLMF 必须与 NLMS 逐步一致。"""
    rng = np.random.RandomState(123)
    N_t, L_t, H_t = 2000, 4, 16
    X = rng.randn(N_t, L_t)
    for M in (1, 2, 3):
        teacher = make_teacher(rng, M, L_t, H_t)
        d = teacher_output(X, teacher, M)
        init = make_student_init(rng, M, L_t, H_t)
        m_frac = train_mlp_deep(X, d, init, 1e-4, 1.0, 1e-6, mode="NLMF")
        m_nlms = train_mlp_deep(X, d, init, 1e-4, 1.0, 1e-6, mode="NLMS")
        assert np.allclose(m_frac, m_nlms), f"alpha=1, M={M}: NLMF != NLMS!"
        print(f"[selftest] alpha=1, M={M}: NLMF == NLMS  [OK]")


# ---------------- main ----------------
def main():
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    selftest_identity()

    if smoke:
        monte, N = 2, 5000
        window = 100
    else:
        monte, N = 100, 50000
        window = 500

    L, H = 4, 16
    DEPTHS = [2, 3]
    mu = 1e-4
    alpha = 0.95
    sigma = 1e-5
    eps = 1e-6

    modes = ["NLMS", "NLMF", "FAST_NLMF"]
    np.random.seed(0)

    mse_all = {M: {m: np.zeros(N) for m in modes} for M in DEPTHS}
    steady_start = int(0.9 * N)
    per_run = {(M, m): [] for M in DEPTHS for m in modes}

    for mc in range(monte):
        print(f"Monte Carlo {mc + 1}/{monte}", flush=True)
        # 同一 monte 内，三种深度共享输入序列与噪声（期刊协议）
        X = np.random.randn(N, L)
        noise = np.sqrt(sigma) * np.random.randn(N)
        for M in DEPTHS:
            teacher = make_teacher(np.random, M, L, H)
            d = teacher_output(X, teacher, M) + noise
            init = make_student_init(np.random, M, L, H)
            for m in modes:
                mse_run = train_mlp_deep(
                    X, d, init, mu, alpha, eps, mode=m)
                mse_all[M][m] += mse_run
                per_run[(M, m)].append(
                    10 * np.log10(np.mean(mse_run[steady_start:]) + eps))

    for M in DEPTHS:
        for m in modes:
            mse_all[M][m] /= monte
            assert np.all(np.isfinite(mse_all[M][m])), f"M={M} {m} NaN/Inf!"

    RES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        RES_DIR / "mlp_deep_curves.npz",
        **{f"M{M}_{m}": mse_all[M][m] for M in DEPTHS for m in modes},
    )
    print("Saved:", RES_DIR / "mlp_deep_curves.npz")

    # ---- 图：1x2 子图，每深度一幅 ----
    # 7.5 in 画布按正文宽 390pt=5.40 in 缩放 0.72 -> 图例 6.5pt / 刻度 7.2pt
    fig, axes = plt.subplots(1, len(DEPTHS), figsize=(7.5, 2.25), sharey=True)
    styles = {
        "NLMS": ("b", "-", "MLP-NLMS-BP"),
        "NLMF": ("g", "-", "MLP-NLMF-BP"),
        "FAST_NLMF": ("r", "-", "MLP-Fast NLMF-BP"),
    }
    for ax, M in zip(axes, DEPTHS):
        for m in modes:
            c, ls, lab = styles[m]
            sm = 10 * np.log10(moving_average(mse_all[M][m], window) + eps)
            ax.plot(sm, color=c, linestyle=ls, linewidth=1.4, label=lab)
        ax.set_xlabel("Iteration")
        ax.grid(True)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Smoothed MSE / dB")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / "mlp_deep_synth.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print("Saved:", out_png)

    # ---- 稳态（末 10%）打印 + CSV ----
    rows = []
    print("\nSteady-state MSE (last 10%, dB):")
    for M in DEPTHS:
        for m in modes:
            v = 10 * np.log10(np.mean(mse_all[M][m][steady_start:]) + eps)
            rows.append((M, m, round(float(v), 4)))
            print(f"  M={M}  {styles[m][2]:20s}: {v:.4f} dB")
    with open(RES_DIR / "mlp_deep_steady.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["M", "mode", "steady_dB"])
        w.writerows(rows)
    print("Saved:", RES_DIR / "mlp_deep_steady.csv")

    # ---- 逐次运行的稳态值 ----
    with open(RES_DIR / "mlp_deep_per_run.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["M", "mode", "run", "steady_dB"])
        for M in DEPTHS:
            for m in modes:
                for i, v in enumerate(per_run[(M, m)]):
                    w.writerow([M, m, i, round(float(v), 6)])
    print("Saved:", RES_DIR / "mlp_deep_per_run.csv")

    print("\nPer-run steady-state spread (dB, ddof=1):")
    for M in DEPTHS:
        print(f"  M={M}")
        for m in modes:
            a = np.asarray(per_run[(M, m)])
            print(f"    {styles[m][2]:20s}: mean {a.mean():8.4f}  "
                  f"std {a.std(ddof=1):.4f}")
        fast = np.asarray(per_run[(M, "FAST_NLMF")])
        best = np.minimum(np.asarray(per_run[(M, "NLMS")]),
                          np.asarray(per_run[(M, "NLMF")]))
        margin = best - fast
        print(f"    paired margin (best baseline - Fast): "
              f"mean {margin.mean():+.4f}  std {margin.std(ddof=1):.4f}  "
              f"Fast wins {int((margin > 0).sum())}/{len(margin)} runs")


if __name__ == "__main__":
    main()
