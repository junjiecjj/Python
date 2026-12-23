"""LFM 的连续 FrFT 采样、FFT 实现和二点离散 FrFT 示例。"""

import numpy as np
import matplotlib.pyplot as plt


def sampled_frft(x, t, order):
    """用 FFT 计算连续 FrFT 的有限和。

    t 是以零为中心的均匀网格。这里演示 0 < order < 2，
    输出网格随旋转角变化。输入采样率应覆盖乘 chirp 后的频带。
    """
    alpha = order * np.pi / 2
    sin_alpha = np.sin(alpha)
    cot_alpha = np.cos(alpha) / sin_alpha
    dt = t[1] - t[0]

    f = np.fft.fftshift(np.fft.fftfreq(x.size, d=dt))
    u = f * sin_alpha
    chirp_in = np.exp(1j * np.pi * cot_alpha * t**2)
    chirp_out = np.exp(1j * np.pi * cot_alpha * u**2)
    spectrum = dt * np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x * chirp_in)))
    X = np.sqrt(1 - 1j * cot_alpha) * chirp_out * spectrum
    return u, X


# 时长 T 内的矩形包络 LFM，采用归一化坐标。
N = 512
T = 8.0
dt = T / N
t = (np.arange(N) - N // 2) * dt
f0 = 2.0
k = -1.0
x = np.exp(1j * np.pi * (k * t**2 + 2 * f0 * t))

# 普通 FFT 与匹配阶次的 FrFT。
alpha_opt = np.arctan2(1.0, -k)
order_opt = 2 * alpha_opt / np.pi
sin_alpha = np.sin(alpha_opt)
cot_alpha = np.cos(alpha_opt) / sin_alpha
f, X_fft = sampled_frft(x, t, 1.0)
u, X_frft = sampled_frft(x, t, order_opt)
u_peak = u[np.argmax(np.abs(X_frft))]
u_expected = f0 * sin_alpha

# 同一组输出坐标上的直接求和，验证 FFT 实现。
phase = (u[:, None]**2 + t[None, :]**2) * cot_alpha
phase -= 2 * np.outer(u, t) / sin_alpha
kernel = np.sqrt(1 - 1j * cot_alpha) * np.exp(1j * np.pi * phase)
X_sum = dt * (kernel @ x)
sum_error = np.linalg.norm(X_sum - X_frft) / np.linalg.norm(X_sum)

# 在归一化网格上扫阶次，用最大点能量占比衡量聚集程度。
orders = np.linspace(0.2, 1.8, 161)
concentration = np.empty_like(orders)
for idx, order in enumerate(orders):
    _, X_trial = sampled_frft(x, t, order)
    power_trial = np.abs(X_trial)**2
    concentration[idx] = power_trial.max() / power_trial.sum()

order_est = orders[np.argmax(concentration)]
k_est = -1 / np.tan(order_est * np.pi / 2)

# 单独验证 DFT 矩阵的分数次幂。F2 的两个特征值为 +1 和 -1。
I2 = np.eye(2)
F2 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
P_plus = (I2 + F2) / 2
P_minus = (I2 - F2) / 2
F2_half = P_plus - 1j * P_minus
matrix_square_error = np.linalg.norm(F2_half @ F2_half - F2)
matrix_unitary_error = np.linalg.norm(F2_half.conj().T @ F2_half - I2)

fft_limit = dt * np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x)))
fft_limit_error = np.linalg.norm(X_fft - fft_limit) / np.linalg.norm(fft_limit)
print(f"理论最优阶 a = {order_opt:.6f}，扫阶结果 a = {order_est:.6f}")
print(f"调频率估计 k = {k_est:.6f}")
print(f"理论峰位 u = {u_expected:.6f}，实测峰位 u = {u_peak:.6f}")
print(f"直接求和与 FFT 实现的相对误差：{sum_error:.3e}")
print(f"a=1 与普通 FFT 的相对误差：{fft_limit_error:.3e}")
print(f"二点 DFrFT 开平方误差：{matrix_square_error:.3e}")
print(f"二点 DFrFT 酉性误差：{matrix_unitary_error:.3e}")

# 连续 FrFT 模幅的解析式，用细网格显示峰和第一组零点。
u_dense = np.linspace(u_expected - 0.8, u_expected + 0.8, 1601)
X_cont_mag = abs(np.sqrt(1 - 1j * cot_alpha)) * T
X_cont_mag *= np.abs(np.sinc(T * (u_dense / sin_alpha - f0)))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 14,
    "axes.labelsize": 18,
    "legend.fontsize": 12,
    "lines.linewidth": 2,
})

fig, axes = plt.subplots(3, 1, figsize=(8, 6), layout="constrained")
axes[0].plot(f, np.abs(X_fft) / np.max(np.abs(X_fft)), color="#255b9f")
axes[0].set_xlim(-4, 8)
axes[0].set_xlabel("FFT coordinate f")
axes[0].set_ylabel("Magnitude")
axes[0].grid(alpha=0.25)

axes[1].plot(u_dense, X_cont_mag / X_cont_mag.max(), label="Continuous", color="#b94c21")
near_peak = np.abs(u - u_expected) <= 0.8
axes[1].plot(
    u[near_peak], np.abs(X_frft[near_peak]) / np.max(np.abs(X_frft)),
    linestyle="none", marker="o", markersize=4, color="#255b9f", label="Sampled"
)
axes[1].set_xlim(u_dense[0], u_dense[-1])
axes[1].set_xlabel("FrFT coordinate u")
axes[1].set_ylabel("Magnitude")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.25)

axes[2].plot(orders, concentration, color="#255b9f")
axes[2].axvline(order_est, color="0.3", linestyle=":", linewidth=1.2)
axes[2].set_xlabel("Fractional order a")
axes[2].set_ylabel("Peak energy\nfraction")
axes[2].grid(alpha=0.25)

plt.show()
