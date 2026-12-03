
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 10 18:00:58 2026

@author: jack
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按E9直接构造完整FIM并求逆，比较距离与速度CRB。"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from Modulations import modulator

np.random.seed(42)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  全局绘图设置
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelsize"] = 18
plt.rcParams["xtick.labelsize"] = 16
plt.rcParams["ytick.labelsize"] = 16
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["lines.linewidth"] = 2
plt.rcParams["lines.markersize"] = 6
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["legend.fontsize"] = 16

#%%>>>>>>>>>>>>>>>>>>>>>>>>  物理参数
N = 256
M = 128
Ncp = N // 4

QAM_mod = 16
Iter = 10000
delta_f = 60e3                      # Hz
fc = 28e9                           # Hz
c = 3e8                             # m/s
dt = 1 / (N * delta_f)               # 快时间采样间隔，s
Tcp = Ncp * dt                      # CP 时长，s
Tsym = (N + Ncp) * dt                # 含 CP 的符号时长，s
Tframe = M * Tsym                    # 用于估算帧内距离迁移的时长，s
SNR_dB = np.arange(-20, 21, 4)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  固定目标场景
# 以归一化时延 tau_q 和归一化多普勒 nu_q 定义 20 个目标。
delay_ratio = np.array([
    2.2528, 5.2224, 8.2944, 11.4688, 14.6432,
    17.8176, 20.9920, 24.1664, 27.1360, 30.1056,
    33.4848, 36.4544, 39.6288, 42.9056, 45.9776,
    49.1520, 52.2240, 55.3984, 58.3680, 61.4400,
]) / N
doppler_ratio = np.array([
    -2.9368888889,  1.1946666667, -0.3982222222,  2.5386666667, -1.7920000000,
     0.6471111111,  2.8871111111, -1.0951111111,  1.9413333333, -2.3893333333,
     0.2488888889, -2.9866666667,  1.4435555556, -0.7964444444,  2.2400000000,
    -1.5431111111,  2.9866666667, -0.1991111111,  0.9457777778, -2.6880000000,
]) / M
tau_bin = N * delay_ratio            # 论文中的归一化时延 tau_q
nu_bin = M * doppler_ratio           # 论文中的归一化多普勒 nu_q
Q = tau_bin.size
alpha = np.ones(Q, dtype=complex)

range_cell = c / (2 * N * delta_f)   # 距离分辨率，m
doppler_cell = 1 / Tframe            # 多普勒频率分辨率，Hz
velocity_cell = c * doppler_cell / (2 * fc)  # 速度分辨率，m/s

target_pos = tau_bin * range_cell       # 物理距离，m
target_speed = nu_bin * velocity_cell   # 径向速度，m/s

#%%>>>>>>>>>>>>>>>>>>>>>>>>  最大允许距离和速度
range_max_cp = c * Tcp / 2           # CP 覆盖距离上限

# 无模糊多普勒区间为 -M/2 <= nu_q < M/2。
speed_max_unambiguous = (M / 2) * velocity_cell

# 式(6)左端为 4*pi*fc*abs(v_q)/(c*delta_f)。
# 0.13 是本仿真采用的检查值。
intra_symbol_limit = 0.13
speed_max_intra = intra_symbol_limit * c * delta_f / (4 * np.pi * fc)

# 式(2)步骤(a)检查帧内时延变化，本仿真取 0.01 个时延 bin 为上限。
migration_limit = 0.01
speed_max_migration = migration_limit * c * dt / (2 * Tframe)

speed_max = min(speed_max_unambiguous, speed_max_intra, speed_max_migration)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  检查目标条件
delay_migration = 2 * target_speed * Tframe / (c * dt)
tau_end_bin = tau_bin - delay_migration
frame_delay_bins = np.stack((tau_bin, tau_end_bin))
if np.any((frame_delay_bins < 0) | (frame_delay_bins > Ncp) | (frame_delay_bins >= N)):
    raise ValueError(f"整帧目标时延须满足 0 <= tau_q <= {Ncp} 且 tau_q < {N}。")

if np.any((nu_bin < -M / 2) | (nu_bin >= M / 2)):
    raise ValueError(f"目标多普勒超出无模糊区间，要求 {-M / 2:g} <= nu_q < {M / 2:g}。")

if np.any(np.abs(target_speed) > speed_max):
    raise ValueError(f"目标绝对速度超过本仿真允许的上限 {speed_max:.3f} m/s。")

if np.unique(np.column_stack((tau_bin, nu_bin)), axis=0).shape[0] != Q:
    raise ValueError("不同目标的时延–多普勒对必须互异。")

#%%>>>>>>>>>>>>>>>>>>>>>>>>  打印八行参数
print(f"距离分辨率 = {range_cell:.3f} m，速度分辨率 = {velocity_cell:.3f} m/s")
print(f"CP 覆盖距离上限 = {range_max_cp:.3f} m，实际最大距离 = {target_pos.max():.3f} m")
print(f"CP 上限对应 tau_q = {Ncp:.3f}，实际最大 tau_q = {tau_bin.max():.3f}")
print(f"无模糊速度上限 = {speed_max_unambiguous:.3f} m/s，"
      f"忽略符号内多普勒速度上限 = {speed_max_intra:.3f} m/s，"
      f"距离迁移速度上限 = {speed_max_migration:.3f} m/s")
print(f"上述速度上限对应的 |nu_q| 依次为 "
      f"{speed_max_unambiguous / velocity_cell:.3f}，"
      f"{speed_max_intra / velocity_cell:.3f}，"
      f"{speed_max_migration / velocity_cell:.3f}")

with np.printoptions(precision=3, floatmode="fixed", linewidth=1000):
    print(f"所有目标的物理距离 (m) = {target_pos}")
    print(f"所有目标的归一化距离 tau_q = {tau_bin}")
    print(f"所有目标的物理速度 (m/s) = {target_speed}，所有目标的 nu_q = {nu_bin}")
#%%>>>>>>>>>>>>>>>>>>>>>>>>  仅由cell/bin构造多目标导向矩阵
# X为(M,N)，按行展开；第mN+k行对应第m个符号、第k个子载波。
k = np.tile(np.arange(N), M)
m = np.repeat(np.arange(M), N)
A = np.exp(-2j * np.pi * k[:, None] * tau_bin[None, :] / N + 2j * np.pi * m[:, None] * nu_bin[None, :] / M)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  Jensen下界：先计算平均FIM，再求逆
# 星座平均能量归一化为1，因此E[J(X)]由单位符号能量直接得到。
D_tau_mean = -2j * np.pi / N * k[:, None] * A * alpha[None, :]
D_nu_mean = 2j * np.pi / M * m[:, None] * A * alpha[None, :]
G_mean = np.column_stack((D_tau_mean, D_nu_mean, A, 1j * A))
J_mean = 2 * np.real(G_mean.conj().T @ G_mean)
J_mean = (J_mean + J_mean.T) / 2
np.linalg.cholesky(J_mean)
C_mean = np.linalg.solve(J_mean, np.eye(4 * Q))
# C_mean = np.linalg.inv(J_mean)     # 直接求逆
# C_mean = np.linalg.pinv(J_mean)    # 原来的伪逆写法，保留供对照
jensen_range = range_cell**2 * np.trace(C_mean[:Q, :Q])
jensen_velocity = velocity_cell**2 * np.trace(C_mean[Q:2 * Q, Q:2 * Q])
print(f"平均FIM的条件数：{np.linalg.cond(J_mean):.6e}")

#%%>>>>>>>>>>>>>>>>>>>>>>>>  逐帧计算条件CRB，再对CRB取平均
samples = {}
delay_curves = {}
doppler_curves = {}
for MOD_TYPE in ["psk", "qam"]:
    modem, Es, bps = modulator(MOD_TYPE, QAM_mod)
    Es = float(Es)
    # 归一化PSK的|X[m,k]|^2恒为1，其条件FIM对所有帧相同。
    nFrame = 1 if MOD_TYPE == "psk" else Iter
    samples[MOD_TYPE] = np.empty((nFrame, 2))
    for trial in range(nFrame):
        bits = np.random.randint(0, 2, M * N * bps)
        X = modem.modulate(bits).reshape(M, N) / np.sqrt(Es)
        Bmat = X.flatten()[:, None] * A
        D_tau = -2j * np.pi / N * k[:, None] * Bmat * alpha[None, :]
        D_nu = 2j * np.pi / M * m[:, None] * Bmat * alpha[None, :]
        # 参数顺序：[tau_bin, nu_bin, alpha_R, alpha_I]，每组含Q个参数。
        G = np.column_stack((D_tau, D_nu, Bmat, 1j * Bmat))
        # E9：sigma_W^2=1，直接构造完整FIM并求逆。
        J = 2 * np.real(G.conj().T @ G)
        J = (J + J.T) / 2
        np.linalg.cholesky(J)         # 检查FIM正定；失败时直接报错，不剔除或重抽样
        C = np.linalg.solve(J, np.eye(4 * Q))
        # C = np.linalg.inv(J)        # 直接求逆，与solve在数学上等价
        # C = np.linalg.pinv(J)       # 原来的伪逆写法，保留供对照
        # C对应归一化参数；乘以各自cell尺度的平方，得到物理量CRB。
        samples[MOD_TYPE][trial, 0] = range_cell**2 * np.trace(C[:Q, :Q])
        samples[MOD_TYPE][trial, 1] = velocity_cell**2 * np.trace(C[Q:2 * Q, Q:2 * Q])
        if (trial + 1) % 500 == 0:
            print(f"{MOD_TYPE.upper()}: {trial + 1}/{nFrame} frames", flush=True)
    name = f"{QAM_mod}-{MOD_TYPE.upper()}"
    delay_curves[name] = samples[MOD_TYPE][:, 0].mean() * 10**(-SNR_dB / 10)
    doppler_curves[name] = samples[MOD_TYPE][:, 1].mean() * 10**(-SNR_dB / 10)
    print(f"{name}, SNR=0 dB: 平均距离CRB之和={samples[MOD_TYPE][:, 0].mean():.12e} m^2")
    print(f"{name}, SNR=0 dB: 平均速度CRB之和={samples[MOD_TYPE][:, 1].mean():.12e} (m/s)^2")

# 相对差异使用“平均CRB之比”；PSK基准不含蒙特卡洛采样误差。
relative_gap = 100 * (samples["qam"].mean(axis=0) / samples["psk"][0] - 1)
relative_se = 100 * samples["qam"].std(axis=0, ddof=1) / np.sqrt(Iter) / samples["psk"][0]
for i, label in enumerate(["距离", "速度"]):
    print(f"{label}: QAM相对PSK的平均差异={relative_gap[i]:.6f}%，MC标准误差={relative_se[i]:.6f}个百分点")
    print(f"  近似95%置信区间=[{relative_gap[i] - 1.96 * relative_se[i]:.6f}, {relative_gap[i] + 1.96 * relative_se[i]:.6f}]%")

# Jensen下界与PSK条件CRB理论上重合，数值计算可能有舍入差异。
delay_curves["Jensen lower bound"] = jensen_range * 10**(-SNR_dB / 10)
doppler_curves["Jensen lower bound"] = jensen_velocity * 10**(-SNR_dB / 10)

#%%>>>>>>>>>>>>>>>>>>>>>>>>  画图并保存PDF
output_dir = os.path.join(os.getcwd(), "fig_3")
os.makedirs(output_dir, exist_ok=True)

colors = ["#F65314", "#00A1F1", "black"]
styles = ["o-", "s--", ":"]
font1 = FontProperties(family="Times New Roman", style="normal", size=16)
file_tag = f"N{N}_M{M}_Q{Q}_{QAM_mod}PSK_{QAM_mod}QAM"

for filename, curves, ylabel in [
    (f"Range_CRB_{file_tag}.pdf", delay_curves, r"Range CRB (m$^2$)"),
    (f"Velocity_CRB_{file_tag}.pdf", doppler_curves, r"Velocity CRB ((m/s)$^2$)")
]:
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for i, (name, CRB) in enumerate(curves.items()):
        ax.plot(SNR_dB, CRB, styles[i], color=colors[i], label=name)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(SNR_dB[0], SNR_dB[-1])
    ax.grid(linestyle=(0, (5, 10)), linewidth=0.5, which="both")
    ax.legend(edgecolor="black", framealpha=1, prop=font1)
    for spine in ax.spines.values():
        spine.set_linewidth(1)
    ax.tick_params(direction="in", top=True, right=True, labelsize=16, width=1)
    save_path = os.path.join(output_dir, filename)
    fig.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.show()
    plt.close(fig)
