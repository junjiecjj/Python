#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证16-QAM相对16-PSK的速度CRB差距是否按Q/(NM)缩小。"""
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import matplotlib.pyplot as plt
from Modulations import modulator

#%%>>>>>>>>>>>>>>>>>>>>>>>>  全局设置
np.random.seed(42)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 14,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "axes.unicode_minus": False,
    "lines.linewidth": 2,
    "lines.markersize": 6,
    "figure.facecolor": "white",
    "legend.fontsize": 13,
    "pdf.fonttype": 42,
})

#%%>>>>>>>>>>>>>>>>>>>>>>>>  OFDM参数、扫描配置和固定目标
delta_f, fc, c = 960e3, 30e9, 3e8
QAM_mod, Iter, batch_size = 16, 1000, 32
frame_sizes = [(32, 32), (64, 32), (64, 64), (128, 64), (128, 128)]
fixed_Q_values = (1, 4, 8)
fixed_frame = (64, 64)
Q_sweep = (1, 2, 4, 6, 8)
target_positions = np.array([4, 34, 4, 34, 14, 24, 14, 24], dtype=float)
target_speeds = np.array([-150, 150, 150, -150, -150, 150, 150, -150], dtype=float)
target_gains = np.ones(target_positions.size, dtype=complex)
qam_modem, Es, bps = modulator("qam", QAM_mod)
Es = float(Es)
# 由旧程序使用的调制器生成星座，再等概率抽样，等价于发送独立均匀比特。
bit_words = np.unpackbits(np.arange(QAM_mod, dtype=np.uint8)[:, None], axis=1)[:, -bps:]
qam_symbols = np.asarray(qam_modem.modulate(bit_words.ravel()))
qam_energy = np.abs(qam_symbols)**2 / Es

frame_sweep_cases = [(N, M, Q) for Q in fixed_Q_values for N, M in frame_sizes]
target_sweep_cases = [(*fixed_frame, Q) for Q in Q_sweep]
cases = list(dict.fromkeys(frame_sweep_cases + target_sweep_cases))
results = {}

#%%>>>>>>>>>>>>>>>>>>>>>>>>  遍历配置并估计相对CRB差距
for N, M, Q in cases:
    K = N * M
    Ncp = N // 4
    dt = 1 / (N * delta_f)
    Tsym = (N + Ncp) * dt
    tau_bin = (2 * target_positions[:Q] / c) / dt
    nu_bin = (2 * fc * target_speeds[:Q] / c) * M * Tsym
    alpha = target_gains[:Q]
    if np.any((tau_bin < 0) | (tau_bin > Ncp)):
        raise ValueError(f"N={N}, M={M}, Q={Q} 有目标超出CP覆盖范围")
    if np.any((nu_bin < -M / 2) | (nu_bin >= M / 2)):
        raise ValueError(f"N={N}, M={M}, Q={Q} 有目标超出无模糊多普勒范围")

    k = np.tile(np.arange(N), M)[:, None]
    m = np.repeat(np.arange(M), N)[:, None]
    A = np.exp(-2j * np.pi * (k / N) * tau_bin + 2j * np.pi * (m / M) * nu_bin)
    D_tau = -2j * np.pi * (k / N) * A * alpha
    D_nu = 2j * np.pi * (m / M) * A * alpha
    G_0 = np.column_stack((D_tau, D_nu, A, 1j * A))
    # 两种星座的FIM都除以NM，这个公共比例在相对差距中抵消。
    J_0 = np.real(G_0.conj().T @ G_0) / K
    J_0 = (J_0 + J_0.T) / 2
    eigenvalues = np.linalg.eigvalsh(J_0)
    if eigenvalues[0] <= 0:
        raise ValueError(f"N={N}, M={M}, Q={Q} 的确定性FIM不是正定矩阵")

    n_params = 4 * Q
    J_psk = 2 * J_0
    indices = np.arange(Q, 2 * Q)
    selector = np.eye(n_params)[:, indices]
    C_psk_cols = np.linalg.solve(J_psk, selector)
    C_psk = np.trace(selector.T @ C_psk_cols)

    # 每列存一个FIM上三角元素的时频权重，方便批量计算Delta_J。
    rows, cols = np.triu_indices(n_params)
    contributions = np.empty((K, rows.size), order="F")
    for p, (r, s) in enumerate(zip(rows, cols)):
        contributions[:, p] = (2 / K) * np.real(G_0[:, r].conj() * G_0[:, s])

    samples = np.empty(Iter)
    for start in range(0, Iter, batch_size):
        count = min(batch_size, Iter - start)
        weights = np.random.choice(qam_energy, size=(count, K))
        upper = (weights - 1) @ contributions
        Delta_J = np.empty((count, n_params, n_params))
        Delta_J[:, rows, cols] = upper
        Delta_J[:, cols, rows] = upper
        J_qam = J_psk + Delta_J

        # 去掉期望为零的一阶项，保留与相对差距等期望的二阶项。
        B = Delta_J @ C_psk_cols
        Y = np.linalg.solve(J_qam, B)
        gap = np.sum(B * Y, axis=(1, 2)) / C_psk
        samples[start:start + count] = 100 * gap

        if start == 0:
            C_qam_cols = np.linalg.solve(J_qam, np.broadcast_to(selector, B.shape))
            direct_gap = np.sum(selector * C_qam_cols, axis=(1, 2)) / C_psk - 1
            linear_term = np.sum(C_psk_cols * B, axis=(1, 2)) / C_psk
            np.testing.assert_allclose(gap - linear_term, direct_gap, rtol=1e-7, atol=1e-11)

    x = K / Q
    mean_gap = samples.mean()
    ci95 = 1.96 * samples.std(ddof=1) / np.sqrt(Iter)
    results[N, M, Q] = (x, mean_gap, ci95)
    print(f"N={N:3d}, M={M:3d}, Q={Q}: NM/Q={x:8.1f}, "
          f"gap={mean_gap:.6g}% +/- {ci95:.2g} p.p., "
          f"scaled gap={x * mean_gap:.4g}, "
          f"eig(J_0)=[{eigenvalues[0]:.4g}, {eigenvalues[-1]:.4g}]", flush=True)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  相对CRB差距与理论衰减速率
fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
colors = ["#F65314", "#00A1F1", "#8A2BE2"]
markers = ["o", "s", "^"]
errorbars = []
for Q, color, marker in zip(fixed_Q_values, colors, markers):
    x, gap, ci95 = np.array(sorted(results[N, M, Q] for N, M in frame_sizes)).T
    errorbars.append(ax.errorbar(x, gap, yerr=ci95, marker=marker, color=color, mfc = 'none', capsize=2, label=fr"Fixed $Q={Q}$"))
    slope = np.polyfit(np.log10(x), np.log10(gap), 1)[0]
    print(f"Q={Q}: log-log slope = {slope:.4f}")

x, gap, ci95 = np.array(sorted(results[case] for case in target_sweep_cases)).T
errorbars.append(ax.errorbar(x, gap, yerr=ci95, fmt="D", markerfacecolor="none",ms = 8, color="#505050", capsize=2, label=fr"Fixed $(N,M)=({fixed_frame[0]},{fixed_frame[1]})$"))

x_data, gap_data, ci_data = np.array(list(results.values())).T
x_ref = np.array([x_data.min(), x_data.max()])
# 参考线用固定的纵向尺度，理论比较的是斜率。
gap_ref = 100.0 / x_ref
reference, = ax.plot(x_ref, gap_ref, "k--", linewidth=1.3, label=r"Slope $-1$ reference")

# 先生成等比主刻度，再用首尾刻度设定显示范围。
x_first_exp = int(np.floor(np.log10(0.96 * x_data.min())))
x_last_exp = int(np.ceil(np.log10(1.04 * x_data.max())))
x_exponents = np.arange(x_first_exp, x_last_exp + 1)
x_ticks = 10.0 ** x_exponents

low_values = np.r_[gap_data - ci_data, gap_ref]
high_values = np.r_[gap_data + ci_data, gap_ref]
y_first_exp = int(np.floor(np.log10(0.96 * low_values[low_values > 0].min())))
y_last_exp = int(np.ceil(np.log10(1.04 * high_values.max())))
y_exponents = np.arange(y_first_exp, y_last_exp + 1)
y_ticks = 10.0 ** y_exponents

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(x_ticks, [fr"$10^{{{exponent}}}$" for exponent in x_exponents])
ax.set_yticks(y_ticks, [fr"$10^{{{exponent}}}$" for exponent in y_exponents])
ax.set_xlim(x_ticks[0], x_ticks[-1])
ax.set_ylim(y_ticks[0], y_ticks[-1])
ax.set(xlabel=r"$NM/Q$", ylabel="Relative velocity CRB gap (%)")
ax.grid(linestyle=(0, (5, 10)), linewidth=0.5, which="major")
legend_handles = [item.lines[0] for item in errorbars] + [reference]
legend_labels = [item.get_label() for item in errorbars] + [reference.get_label()]
ax.legend(legend_handles, legend_labels, loc="lower left", labelspacing=0.3, edgecolor="black", framealpha=1)
ax.tick_params(direction="in", top=True, right=True, width=1, which="both")
ax.tick_params(axis="x", pad=7)
ax.tick_params(axis="y", pad=5)
for spine in ax.spines.values():
    spine.set_linewidth(1)

output_dir = Path("fig_OFDM_CRB_asymptotic")
output_dir.mkdir(exist_ok=True)
fig.savefig(output_dir / "OFDM_CRB_Gap_Velocity.pdf", bbox_inches="tight")
plt.show()
plt.close(fig)










