#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig. 4 of the CP-OFDM paper: relative 16-QAM/16-PSK CRB gaps via (79)."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from Modulations import modulator
np.random.seed(42)
#%%>>>>>>>>>>>>>>>>>>>>>>>>  参数与固定目标场景
delta_f, fc, c = 60e3, 28e9, 3e8
QAM_mod, Iter, batch_size = 16, 3000, 32
rng = np.random.default_rng(42)
frame_sizes = [(32, 32), (64, 32), (64, 64), (128, 64), (128, 128)]
fixed_Q_values = (1, 4, 8)
fixed_frame = (64, 64)
Q_sweep = (1, 2, 4, 6, 8)

delay_ratio = np.array([0.0256, 0.2176, 0.0256, 0.2176, 0.0896, 0.1536, 0.0896, 0.1536])
doppler_ratio = np.array([-0.01875, 0.01875, 0.01875, -0.01875, -0.01875, 0.01875, 0.01875, -0.01875])
target_gains = np.ones(delay_ratio.size, dtype=complex)
intra_doppler_limit = 0.10  # 式 (6) 左端的仿真检查阈值
migration_limit = 0.01     # 式 (2) 的帧内距离迁移阈值，单位为时延 bin

qam_modem, Es, bps = modulator("qam", QAM_mod)
constellation = np.asarray(qam_modem.constellation)
energies = np.abs(constellation)**2 / Es
w_min, w_max = energies.min(), energies.max()
kappa = np.mean(energies**2)
if w_min <= 0 or not np.isclose(energies.mean(), 1.0):
    raise ValueError("须使用平均归一化能量为 1 且最小符号能量严格为正的星座。")

frame_sweep_cases = [(N, M, Q) for Q in fixed_Q_values for N, M in frame_sizes]
target_sweep_cases = [(*fixed_frame, Q) for Q in Q_sweep]
cases = list(dict.fromkeys(frame_sweep_cases + target_sweep_cases))
results = {}
bound_results = {}  # 保存各配置已算出的理论界，供绘图使用。

#%%>>>>>>>>>>>>>>>>>>>>>>>>  式 (79) 的蒙特卡洛估计
for N, M, Q in cases:
    K, Ncp = N * M, N // 4
    dt = 1 / (N * delta_f)
    Tsym = (N + Ncp) * dt
    tau_bin = N * delay_ratio[:Q]
    nu_bin = M * doppler_ratio[:Q]
    alpha = target_gains[:Q]
    fd = nu_bin / (M * Tsym)
    target_speed = c * fd / (2 * fc)
    delay_migration = 2 * target_speed * M * Tsym / (c * dt)
    frame_delays = np.stack((tau_bin, tau_bin - delay_migration))
    intra_doppler = np.max(2 * np.pi * np.abs(fd) / delta_f)
    max_migration = np.max(np.abs(delay_migration))
    if np.any((frame_delays < 0) | (frame_delays > Ncp)):
        raise ValueError(f"{(N, M, Q)} 有目标超出 CP 覆盖范围。")
    if np.any((nu_bin < -M / 2) | (nu_bin >= M / 2)):
        raise ValueError(f"{(N, M, Q)} 有目标超出无模糊多普勒区间。")
    if intra_doppler > intra_doppler_limit or max_migration > migration_limit:
        raise ValueError(f"{(N, M, Q)} 不满足式 (2) 或式 (6) 的仿真阈值。")
    if np.unique(np.column_stack((tau_bin, nu_bin)), axis=0).shape[0] != Q:
        raise ValueError(f"{(N, M, Q)} 的目标数与不同的时延–多普勒对数不一致。")

    k = np.tile(np.arange(N), M)[:, None] / N
    m = np.repeat(np.arange(M), N)[:, None] / M
    A = np.exp(2j * np.pi * (m * nu_bin - k * tau_bin))
    G_0 = np.column_stack((-2j * np.pi * k * A * alpha, 2j * np.pi * m * A * alpha, A, 1j * A))
    J_0 = np.real(G_0.conj().T @ G_0) / K  # 式 (50)，亦为归一化 PSK FIM
    eig_min, eig_max = np.linalg.eigvalsh(J_0)[[0, -1]]
    if eig_min <= 0:
        raise ValueError(f"{(N, M, Q)} 的 J_0 不是正定矩阵。")

    # 一次取完整逆 FIM 中与时延、多普勒对应的列。
    selector = np.eye(4 * Q)[:, :2 * Q]
    X = np.linalg.solve(J_0, selector)
    psk_traces = np.sum(X * selector, axis=0).reshape(2, Q).sum(axis=1)

    rows, cols = np.triu_indices(4 * Q)
    contributions = np.empty((K, rows.size), order="F")
    for j, (r, s) in enumerate(zip(rows, cols)):
        contributions[:, j] = np.real(G_0[:, r].conj() * G_0[:, s]) / K
    # or
    # rows, cols = np.triu_indices(4 * Q)
    # contributions = np.empty((K, rows.size), order="F")
    # for i in range(K):
    #     g_i = G_0[i, :]
    #     B_i = np.real(np.outer(g_i.conj(), g_i))  # (24, 24)
    #     contributions[i, :] = B_i[rows, cols] / K  # (300,)

    gap_frames = np.empty((Iter, 2))
    for start in range(0, Iter, batch_size):
        count = min(batch_size, Iter - start)
        bits = rng.integers(0, 2, size=(count, K, bps), dtype=np.uint8)
        # 按调制器的星座表批量映射每帧的独立随机比特，与 modem.modulate 一致。
        symbol_indices = np.packbits(bits, axis=-1)[..., 0] >> (8 - bps)
        symbols = constellation[symbol_indices]
        weights = np.abs(symbols)**2 / Es

        upper1 = (weights - 1) @ contributions
        delta_J = np.empty((count, 4 * Q, 4 * Q))
        delta_J[:, rows, cols] = upper1
        delta_J[:, cols, rows] = upper1
        J_qam = J_0 + delta_J

        # 式 (79) 换回原坐标后使用 B = (J_qam - J_0) J_0^{-1} selector。
        B = delta_J @ X
        Y = np.linalg.solve(J_qam, B)
        increment = np.sum(B * Y, axis=1).reshape(count, 2, Q).sum(axis=2)
        gap_frames[start:start + count] = increment / psk_traces

    gap = gap_frames.mean(axis=0)
    ci95 = 1.96 * gap_frames.std(axis=0, ddof=1) / np.sqrt(Iter)
    x = K / Q
    lower = (kappa - 1) / (w_max * eig_max * x)
    upper = (kappa - 1) * (2 + 8 * np.pi**2 * np.max(np.abs(alpha)**2)) / (w_min * eig_min * x)
    if np.any(gap <= 0) or np.any((gap + ci95 < lower) | (gap - ci95 > upper)):
        raise ValueError(f"{(N, M, Q)} 的估计结果须为正且与式 (51) 相容。")
    results[N, M, Q] = (x, 100 * gap)
    bound_results[N, M, Q] = (100 * lower, 100 * upper)
    print(f"{(N, M, Q)}  NM/Q={x:7.0f}  eig(J_0)=[{eig_min:.4g}, {eig_max:.4g}]  "
          f"(6)={intra_doppler:.4g}  migration={max_migration:.3g} bin")
    print(f"  Range/velocity gap (%) = {100 * gap},  95% half-width (p.p.) = {100 * ci95}")
    print(f"  Eq. (51) bounds (%) = [{100 * lower:.4g}, {100 * upper:.4g}],  scaled gap = {x * gap}")

#%%>>>>>>>>>>>>>>>>>>>>>>>>  Fig. 4(a) 与 Fig. 4(b)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 14, "axes.labelsize": 18, "legend.fontsize": 13,
    "lines.markersize": 6, "figure.facecolor": "white", "pdf.fonttype": 42,
})
curve_specs = [
    ([(N, M, Q) for N, M in frame_sizes], color, marker, fr"Fixed $Q={Q}$")
    for Q, color, marker in zip(fixed_Q_values, ["#F65314", "#00A1F1", "#8A2BE2"], ["o", "s", "^"])
]
curve_specs.append((target_sweep_cases, "#505050", "D", fr"Fixed $(N,M)=({fixed_frame[0]},{fixed_frame[1]})$"))

x_data = np.array([x for x, gap_pct in results.values()])
x_ref = np.array([x_data.min(), x_data.max()])
gap_ref = 100 / x_ref
x_left = 10.0**np.floor(np.log10(0.96 * x_ref[0]))
x_right = 1.25 * x_ref[1]
y_data = np.r_[np.concatenate([gap_pct for x, gap_pct in results.values()]), gap_ref]
y_limits = (10.0**np.floor(np.log10(0.96 * y_data.min())), 10.0**np.ceil(np.log10(1.04 * y_data.max())))
output_dir = "./fig_4/"
Path(output_dir).mkdir(parents=True, exist_ok=True)

for a, (quantity, filename) in enumerate([("range", "Fig4a_Range_CRB_Gap.pdf"), ("velocity", "Fig4b_Velocity_CRB_Gap.pdf")]):
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for curve_cases, color, marker, label in curve_specs:
        x, gap_pct = np.array(sorted((results[case][0], results[case][1][a]) for case in curve_cases)).T
        ax.loglog(x, gap_pct, color=color, marker=marker, markerfacecolor="none", linewidth=0.7, markersize=8 if marker == "D" else 6, label=label)
        slope = np.polyfit(np.log10(x), np.log10(gap_pct), 1)[0]
        print(f"{quantity}, {label}: log-log slope = {slope:.4f}")
    ax.loglog(x_ref, gap_ref, "k--", linewidth=1.3, label=r"Slope $-1$ reference")
    ax.set(xlim=(x_left, x_right), ylim=y_limits, xlabel=r"$NM/Q$", ylabel=f"Relative {quantity} CRB gap (%)")
    ax.grid(linestyle=(0, (5, 10)), linewidth=0.5, which="major")
    ax.legend(loc="lower left", labelspacing=0.3, edgecolor="black", framealpha=1)
    ax.tick_params(direction="in", top=True, right=True, width=1, which="both")
    ax.tick_params(axis="x", pad=7)
    ax.tick_params(axis="y", pad=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1)
    fig.savefig(output_dir + filename, bbox_inches="tight")
#%%>>>>>>>>>>>>>>>>>>>>>>>>  Fig. 4(c) 固定 Q 时的式 (51) 上下界
bound_q = max(fixed_Q_values)
bound_cases = sorted([(N, M, bound_q) for N, M in frame_sizes], key=lambda case: results[case][0])
bound_x = np.array([results[case][0] for case in bound_cases])
bound_gaps = np.array([results[case][1] for case in bound_cases])
lower_pct, upper_pct = np.array([bound_results[case] for case in bound_cases]).T
gap_plot_styles = [("Range", "#0072B2", "o", "-"), ("Velocity", "#D55E00", "s", "--")]

fig_bounds, ax_bounds = plt.subplots(figsize=(6, 4.3), constrained_layout=True)
ax_bounds.fill_between(bound_x, lower_pct, upper_pct, color="#DDE3EA", alpha=0.50)
for a, (quantity, color, marker, linestyle) in enumerate(gap_plot_styles):
    ax_bounds.loglog(bound_x, bound_gaps[:, a], color=color, marker=marker, linestyle=linestyle, markerfacecolor="white", linewidth=1.3, label=f"{quantity} simulation")
ax_bounds.loglog(bound_x, upper_pct, color="#303030", linestyle=(0, (5, 2)), linewidth=1.1, label="Upper bound (51)")
ax_bounds.loglog(bound_x, lower_pct, color="#303030", linestyle=":", linewidth=1.3, label="Lower bound (51)")
ax_bounds.set_xticks(np.unique(bound_x), [f"{x:g}" for x in np.unique(bound_x)])
ax_bounds.set(xlabel=fr"$NM/Q$ (fixed $Q={bound_q}$)", ylabel="Relative CRB gap (%)")
ax_bounds.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=1.1, fontsize=11, labelspacing=0.3, frameon=False)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  Fig. 4(d) 固定 N、M 时，理论界与仿真 gap 的倍数
tightness_cases = sorted(target_sweep_cases, key=lambda case: case[2])
tightness_gaps = np.array([results[case][1] for case in tightness_cases])
tightness_lower, tightness_upper = np.array([bound_results[case] for case in tightness_cases]).T
lower_ratio = tightness_lower[:, None] / tightness_gaps
upper_ratio = tightness_upper[:, None] / tightness_gaps
target_rows = np.arange(len(tightness_cases))

fig_tightness, ax_tightness = plt.subplots(figsize=(6, 4.3), constrained_layout=True)
fig_tightness.suptitle(fr"Fixed $(N,M)=({fixed_frame[0]},{fixed_frame[1]})$")
ax_tightness.axvline(1, color="#303030", linestyle="--", linewidth=1.1, label="Simulation = 1")
for a, (quantity, color, marker, linestyle) in enumerate(gap_plot_styles):
    y = target_rows + (-0.14 if a == 0 else 0.14)
    ax_tightness.hlines(y, lower_ratio[:, a], upper_ratio[:, a], color=color, linestyle=linestyle, linewidth=1.2)
    ax_tightness.scatter(lower_ratio[:, a], y, color=color, marker="|", s=58, linewidths=1.3)
    ax_tightness.scatter(upper_ratio[:, a], y, color=color, marker="|", s=58, linewidths=1.3)
    ax_tightness.scatter(np.ones_like(y), y, edgecolor=color, facecolor="white", marker=marker, s=30, linewidths=1.25, label=quantity, zorder=4)
ax_tightness.set_xscale("log")
ax_tightness.set_xlim(min(1.0, lower_ratio.min()) / 2, 2 * max(1.0, upper_ratio.max()))
ax_tightness.set_ylim(len(tightness_cases) - 0.55, -0.55)
ax_tightness.set_yticks(target_rows, [str(case[2]) for case in tightness_cases])
ax_tightness.set(xlabel="Theoretical bound / simulated gap", ylabel=r"Target count $Q$")
ax_tightness.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=11, frameon=False)

for fig, ax, filename in [(fig_bounds, ax_bounds, "Fig4c_CRB_Gap_Theory_Bounds.pdf"), (fig_tightness, ax_tightness, "Fig4d_CRB_Gap_Bound_Tightness.pdf"),]:
    ax.set_axisbelow(True)
    ax.grid(linestyle=(0, (5, 10)), linewidth=0.5, which="major")
    ax.tick_params(direction="in", top=True, right=True, width=1, which="both")
    fig.savefig(Path(output_dir) / filename, bbox_inches="tight")
plt.show()














