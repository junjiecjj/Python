import numpy as np
import matplotlib.pyplot as plt

# 雷达参数与三个散射体的初始距离、径向速度和复幅度
c = 3e8
carrier = 5e9
wavelength = c / carrier
bandwidth = 2e6
pulse_width = 40e-6
pri = 200e-6
sample_rate = 10e6
num_pulses = 32
noise_power = 0.25
pfa = 1e-7
ranges = np.array([9000.0, 13500.0, 19500.0])
velocities = np.array([0.0, 37.5, -28.125])
amplitudes = np.array([5.0, 1.0, 0.85])

# 发射：每个 PRI 重复发送一个复基带 LFM 脉冲
num_fast = round(pri * sample_rate)
num_lfm = round(pulse_width * sample_rate)
fast_time = np.arange(num_fast) / sample_rate
slow_time = np.arange(num_pulses) * pri
chirp_time = (np.arange(num_lfm) - (num_lfm - 1) / 2) / sample_rate
chirp = np.exp(1j * np.pi * (bandwidth / pulse_width) * chirp_time**2)
chirp_energy = np.vdot(chirp, chirp).real

# 回波：整数采样点时延，固定距离门，快慢时间均计入多普勒相位
delay_bins = np.rint(2 * ranges * sample_rate / c).astype(int)
dopplers = 2 * velocities / wavelength
received = np.zeros((num_pulses, num_fast), dtype=complex)
for delay, doppler, amplitude in zip(delay_bins, dopplers, amplitudes):
    echo_bins = slice(delay, delay + num_lfm)
    echo_time = slow_time[:, None] + fast_time[None, echo_bins]
    received[:, echo_bins] += amplitude * chirp * np.exp(2j * np.pi * doppler * echo_time)

rng = np.random.default_rng(0)
received += np.sqrt(noise_power / 2) * (rng.standard_normal(received.shape) + 1j * rng.standard_normal(received.shape))
received[:, :num_lfm] = 0.0  # 发射期间接收机闭锁

# 脉压：沿快时间做线性卷积，取回波起点对应的距离索引
matched_filter = chirp[::-1].conj() / chirp_energy
linear_length = num_fast + num_lfm - 1
fft_length = 1 << (linear_length - 1).bit_length()
echo_fft = np.fft.fft(received, fft_length, axis=1)
filter_fft = np.fft.fft(matched_filter, fft_length)
pc_full = np.fft.ifft(echo_fft * filter_fft, axis=1)
pc = pc_full[:, num_lfm - 1:num_lfm - 1 + num_fast]
range_km = c * np.arange(num_fast) / (2 * sample_rate * 1000)

# MTI：同一距离单元的相邻复数脉压样本相减
mti = np.diff(pc, axis=0)
profile_pc = np.sqrt(np.mean(np.abs(pc)**2, axis=0))
profile_mti = np.sqrt(np.mean(np.abs(mti)**2, axis=0))

# MTD：两条支路共用 32 点多普勒栅格，各自按实际脉冲数归一化
mtd_pc = np.fft.fftshift(np.fft.fft(pc, num_pulses, axis=0), axes=0) / len(pc)
mtd_mti = np.fft.fftshift(np.fft.fft(mti, num_pulses, axis=0), axes=0) / len(mti)
doppler_axis = np.fft.fftshift(np.fft.fftfreq(num_pulses, d=pri))
velocity_axis = wavelength * doppler_axis / 2

# 固定门限检测：在直接 MTD 支路中，报告每个非零多普勒通道的最强有效距离峰
valid_bins = np.arange(num_lfm, num_fast - num_lfm + 1)
mtd_power = np.abs(mtd_pc)**2
threshold = -noise_power / (chirp_energy * num_pulses) * np.log(pfa)
peak_bins = valid_bins[np.argmax(mtd_power[:, valid_bins], axis=1)]
peak_power = mtd_power[np.arange(num_pulses), peak_bins]
detected = np.flatnonzero((doppler_axis != 0) & (peak_power > threshold))

print(f"Pulse compression shape: {pc.shape}, MTI shape: {mti.shape}")
for channel in detected:
    print(f"Range {range_km[peak_bins[channel]]:.3f} km,  radial velocity {velocity_axis[channel]:+.3f} m/s")


def amplitude_db(amplitude):
    return 20 * np.log10(np.maximum(np.abs(amplitude), 1e-10))


plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 16, "lines.linewidth": 2,
})
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
for ax, profile, title, color in zip(
    axes[0], (profile_pc, profile_mti), ("(a) Before MTI", "(b) After two-pulse MTI"),
    ("#224A80", "#BC5121"),
):
    ax.plot(range_km, amplitude_db(profile), color=color)
    ax.set_title(title)
    ax.set_ylim(-41, 18)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
axes[0, 0].set_ylabel("RMS amplitude (dB)")
axes[0, 1].tick_params(labelleft=False)

range_step = range_km[1] - range_km[0]
velocity_step = velocity_axis[1] - velocity_axis[0]
range_bounds = (range_km[valid_bins[0]], range_km[valid_bins[-1]])
extent = (range_km[0] - range_step / 2, range_km[-1] + range_step / 2, velocity_axis[0] - velocity_step / 2, velocity_axis[-1] + velocity_step / 2)
for ax, values, title in zip(
    axes[1], (mtd_pc, mtd_mti), ("(c) MTD of compressed echoes", "(d) MTD after two-pulse MTI"),
):
    image = ax.imshow(amplitude_db(values), origin="lower", extent=extent, aspect="auto", interpolation="nearest", cmap="viridis", vmin=-38, vmax=15)
    ax.axhline(0, color="white", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set(xlim=range_bounds, xticks=[range_bounds[0], *(ranges / 1000), range_bounds[-1]], xlabel="Range (km)", title=title)
axes[1, 0].set_ylabel("Radial velocity (m/s)")
axes[1, 1].tick_params(labelleft=False)
fig.colorbar(image, ax=axes[1], pad=0.02, label="Amplitude (dB)")
plt.show()










