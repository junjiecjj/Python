#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证16-QAM相对16-PSK的测速CRB及其相对差距，采用直接蒙特卡洛。"""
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
delta_f, fc, c = 60e3, 30e9, 3e8
SNR_dB = 10.0
sigma_W2 = 10.0 ** (-SNR_dB / 10.0)  # 发射符号归一化后平均能量为1
QAM_mod, Iter, batch_size = 16, 1000, 32
frame_sizes = [(32, 32), (64, 32), (64, 64), (128, 64), (128, 128)]
fixed_Q_values = (1, 4, 8)
fixed_frame = (64, 64)
Q_sweep = (1, 2, 4, 6, 8)

# 按原960 kHz场景缩放距离和速度，保持归一化时延和多普勒。
target_scale = 960e3 / delta_f
target_positions = np.array([4, 34, 4, 34, 14, 24, 14, 24], dtype=float) * target_scale  # m
target_speeds = np.array([-150, 150, 150, -150, -150, 150, 150, -150], dtype=float) / target_scale  # m/s
target_gains = np.ones(target_positions.size, dtype=complex)
qam_modem, Es, bps = modulator("qam", QAM_mod)
Es = float(Es)

frame_sweep_cases = [(N, M, Q) for Q in fixed_Q_values for N, M in frame_sizes]
target_sweep_cases = [(*fixed_frame, Q) for Q in Q_sweep]
cases = list(dict.fromkeys(frame_sweep_cases + target_sweep_cases))
results = {}

if Iter < 2 or batch_size < 1:
    raise ValueError("计算蒙特卡洛置信区间要求 Iter >= 2 且 batch_size >= 1。")
print(f"Δf={delta_f / 1e3:g} kHz, SNR={SNR_dB:g} dB, QAM帧数={Iter}")
print("测速CRB按目标取平均，单位为 (m/s)^2。")

#%%>>>>>>>>>>>>>>>>>>>>>>>>  逐配置计算PSK CRB和QAM平均CRB
for N, M, Q in cases:
    K = N * M
    Ncp = N // 4
    dt = 1 / (N * delta_f)
    Tcp = Ncp * dt
    Tsym = (N + Ncp) * dt
    range_max = c * Tcp / 2                 # CP覆盖距离上限，m
    speed_max = c / (4 * fc * Tsym)          # 单侧无模糊速度上限，m/s
    range_cell = c / (2 * N * delta_f)       # 每个时延bin对应的距离增量，m/bin
    velocity_cell = c / (2 * fc * M * Tsym)  # 每个多普勒bin对应的速度增量，(m/s)/bin

    if not 1 <= Q <= target_positions.size:
        raise ValueError(f"N={N}, M={M}, Q={Q}：固定目标数不足或 Q 小于1。")
    target_pos = target_positions[:Q]
    target_speed = target_speeds[:Q]
    alpha = target_gains[:Q]
    if not np.all((0.0 <= target_pos) & (target_pos <= range_max)):
        raise ValueError(f"N={N}, M={M}, Q={Q}：目标距离须在 [0, {range_max:g}] m 内。")
    if not np.all((-speed_max <= target_speed) & (target_speed < speed_max)):
        raise ValueError(f"N={N}, M={M}, Q={Q}：目标速度须在 [{-speed_max:g}, {speed_max:g}) m/s 内。")
    tau_bin = target_pos / range_cell
    nu_bin = target_speed / velocity_cell

    k = np.tile(np.arange(N), M)[:, None]
    m = np.repeat(np.arange(M), N)[:, None]
    A = np.exp(-2j * np.pi * (k / N) * tau_bin + 2j * np.pi * (m / M) * nu_bin)
    D_tau = -2j * np.pi * (k / N) * A * alpha
    D_nu = 2j * np.pi * (m / M) * A * alpha
    G_0 = np.column_stack((D_tau, D_nu, A, 1j * A))

    # PSK的归一化符号能量恒为1，每组参数只需求一次CRB。
    J_psk = (2 / sigma_W2) * np.real(G_0.conj().T @ G_0)
    J_psk = (J_psk + J_psk.T) / 2
    np.linalg.cholesky(J_psk)

    n_params = 4 * Q
    indices = np.arange(Q, 2 * Q)
    target_columns = np.arange(Q)
    selector = np.eye(n_params)[:, indices]
    physical_scale = velocity_cell ** 2
    C_psk_cols = np.linalg.solve(J_psk, selector)
    psk_crb = physical_scale * C_psk_cols[indices, target_columns].mean()

    # 预存每个时频位置对FIM上三角元素的贡献，按帧加权得到完整FIM。
    rows, cols = np.triu_indices(n_params)
    contributions = np.empty((K, rows.size), order="F")
    for p, (r, s) in enumerate(zip(rows, cols)):
        contributions[:, p] = (2 / sigma_W2) * np.real(G_0[:, r].conj() * G_0[:, s])

    qam_crb_frames = np.empty(Iter)
    for start in range(0, Iter, batch_size):
        count = min(batch_size, Iter - start)

        # 每帧独立生成NM×bps个比特，用原调制器映射后计算归一化符号能量。
        bits = np.random.randint(0, 2, size=(count, K, bps), dtype=np.uint8)
        qam_symbols = np.asarray(qam_modem.modulate(bits.ravel())).reshape(count, K)
        weights = np.abs(qam_symbols) ** 2 / Es

        upper = weights @ contributions
        J_qam = np.empty((count, n_params, n_params))
        J_qam[:, rows, cols] = upper
        J_qam[:, cols, rows] = upper
        C_qam_cols = np.linalg.solve(
            J_qam, np.broadcast_to(selector, (count, n_params, Q))
        )
        qam_crb_frames[start:start + count] = (
            physical_scale * C_qam_cols[:, indices, target_columns].mean(axis=1)
        )

    # 先平均逐帧QAM CRB，再与同一SNR下的PSK CRB比较。
    qam_crb_mean = qam_crb_frames.mean()
    mean_gap = 100 * (qam_crb_mean / psk_crb - 1)
    ci95 = 100 * 1.96 * qam_crb_frames.std(ddof=1) / (np.sqrt(Iter) * psk_crb)
    x = K / Q
    results[N, M, Q] = (x, mean_gap, ci95)
    print(f"N={N:3d}, M={M:3d}, Q={Q}: NM/Q={x:8.1f}, "
          f"PSK CRB={psk_crb:.8e}, QAM平均CRB={qam_crb_mean:.8e} (m/s)^2, "
          f"gap={mean_gap:.6g}% ± {ci95:.2g}个百分点", flush=True)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  相对CRB差距与理论衰减速率
fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
colors = ["#F65314", "#00A1F1", "#8A2BE2"]
markers = ["o", "s", "^"]
errorbars = []
for Q, color, marker in zip(fixed_Q_values, colors, markers):
    x, gap, ci95 = np.array(sorted(results[N, M, Q] for N, M in frame_sizes)).T
    errorbars.append(ax.errorbar(x, gap, yerr=ci95, marker=marker, color=color, mfc = 'none', capsize=2, label=fr"Fixed $Q={Q}$"))
    if np.all(gap > 0):
        slope = np.polyfit(np.log10(x), np.log10(gap), 1)[0]
        print(f"Q={Q}: log-log slope = {slope:.4f}")
    else:
        print(f"Q={Q}: 部分gap估计值非正，跳过log-log斜率拟合。")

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

ax.set_xscale("log")
ax.set_xticks(x_ticks, [fr"$10^{{{exponent}}}$" for exponent in x_exponents])
ax.set_xlim(x_ticks[0], x_ticks[-1])

low_values = np.r_[gap_data - ci_data, gap_ref]
high_values = np.r_[gap_data + ci_data, gap_ref]
if low_values.min() > 0:
    y_first_exp = int(np.floor(np.log10(0.96 * low_values.min())))
    y_last_exp = int(np.ceil(np.log10(1.04 * high_values.max())))
    y_exponents = np.arange(y_first_exp, y_last_exp + 1)
    y_ticks = 10.0 ** y_exponents
    ax.set_yscale("log")
    ax.set_yticks(y_ticks, [fr"$10^{{{exponent}}}$" for exponent in y_exponents])
    ax.set_ylim(y_ticks[0], y_ticks[-1])
else:
    # 让跨零的置信区间和负的gap估计值按原值显示。
    ax.set_yscale("symlog", linthresh=gap_ref.min())
    print("部分置信区间达到或跨过零，纵轴采用对称对数刻度。")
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
