import os
import numpy as np
import astropy.io.fits as fits
import matplotlib.pyplot as plt
from scipy.signal import welch

# ============================================================
# USER PARAMETERS
# ============================================================
folder = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-13-19'
fs = 500                 # Hz
D = 1.52                 # m  (telescope diameter)

# modes to use (skip tip/tilt + a few low modes)
modes_to_use = range(6, 40)

# Welch PSD
nperseg = 4096
noverlap = nperseg // 2

# Frequency band where you compute the characteristic frequency (avoid LF + vibrations)
f_char_min, f_char_max = 2.0, 40.0

# Optional: vibration notch to ignore within the centroid integral (e.g. telescope vibration)
vib_band = (70.0, 90.0)  # set to None if you don't want a notch

# ============================================================
# LOAD TELEMETRY
# ============================================================
res = fits.getdata(os.path.join(folder, 'modes_in.fits'))  # residuals / WFS modal meas

# ============================================================
# HELPERS
# ============================================================
def modal_psd(x, fs, nperseg=4096, noverlap=2048):
    x = np.asarray(x, float)
    x -= np.mean(x)
    f, Pxx = welch(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window='hann',
        detrend=False,
        scaling='density'
    )
    return f, Pxx

def characteristic_frequency(f, Pxx, fmin=2.0, fmax=40.0, vib_band=None):
    """
    Broadband characteristic frequency:
      f_c = ∫ f P(f) df / ∫ P(f) df
    computed over [fmin, fmax], optionally excluding vib_band.
    """
    f = np.asarray(f)
    Pxx = np.asarray(Pxx)

    sel = (f >= fmin) & (f <= fmax)

    if vib_band is not None:
        sel &= ~((f >= vib_band[0]) & (f <= vib_band[1]))

    fb = f[sel]
    Pb = Pxx[sel]

    if fb.size < 5 or np.sum(Pb) <= 0:
        return np.nan

    return float(np.sum(fb * Pb) / np.sum(Pb))

def kl_spatial_frequency(mode_index, D):
    """
    Practical KL spatial frequency approximation [rad/m].
    """
    return np.sqrt(mode_index + 1) / D

def wind_speed_from_fchar(f_char, mode_index, D):
    """
    v ≈ 2π f_char / k_m
    """
    k_m = kl_spatial_frequency(mode_index, D)
    return float(2 * np.pi * f_char / k_m)

# ============================================================
# ESTIMATE WIND SPEED USING BROADBAND CHARACTERISTIC FREQUENCY
# ============================================================
used_modes = []
f_chars = []
winds = []

for m in modes_to_use:
    if m >= res.shape[1]:
        break

    f, Pxx = modal_psd(res[:, m], fs, nperseg=nperseg, noverlap=noverlap)

    f_char = characteristic_frequency(
        f, Pxx, fmin=f_char_min, fmax=f_char_max, vib_band=vib_band
    )
    if not np.isfinite(f_char):
        continue

    v = wind_speed_from_fchar(f_char, m, D)

    used_modes.append(m)
    f_chars.append(f_char)
    winds.append(v)

used_modes = np.array(used_modes)
f_chars = np.array(f_chars)
winds = np.array(winds)

if winds.size == 0:
    raise RuntimeError("No valid f_char computed. Try adjusting f_char_min/f_char_max or nperseg.")

# Robust summary (median is best)
v_med = float(np.median(winds))
v_mean = float(np.mean(winds))
v_std = float(np.std(winds))

print("Wind speed estimate from broadband characteristic frequency (no peak picking)")
print(f"D = {D:.2f} m, fs = {fs} Hz")
print(f"f_char band: [{f_char_min:.1f}, {f_char_max:.1f}] Hz")
if vib_band is not None:
    print(f"excluded vib band: [{vib_band[0]:.1f}, {vib_band[1]:.1f}] Hz")
print(f"modes used: {used_modes[0]}..{used_modes[-1]}  (N={len(used_modes)})")
print(f"wind speed: median = {v_med:.2f} m/s, mean = {v_mean:.2f} m/s, std = {v_std:.2f} m/s")

# ============================================================
# PLOTS
# ============================================================
# 1) f_char vs mode (sanity)
plt.figure(figsize=(10, 4))
plt.plot(used_modes, f_chars, 'o')
plt.xlabel("Mode index")
plt.ylabel("Characteristic frequency f_char [Hz]")
plt.title("Broadband characteristic frequency per mode")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 2) Wind speed per mode
plt.figure(figsize=(10, 4))
plt.plot(used_modes, winds, 'o')
plt.axhline(v_med, linestyle='--', label=f"median = {v_med:.2f} m/s")
plt.xlabel("Mode index")
plt.ylabel("Estimated wind speed [m/s]")
plt.title("Wind speed estimate per mode (broadband centroid)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# 3) Validation plot: f_char vs sqrt(mode+1) should be ~linear if frozen flow dominates
plt.figure(figsize=(10, 4))
plt.plot(np.sqrt(used_modes + 1), f_chars, 'o')
# quick line fit
a, b = np.polyfit(np.sqrt(used_modes + 1), f_chars, 1)
x = np.linspace(np.sqrt(used_modes.min() + 1), np.sqrt(used_modes.max() + 1), 200)
plt.plot(x, a*x + b, '-')
plt.xlabel("sqrt(mode + 1)")
plt.ylabel("Characteristic frequency f_char [Hz]")
plt.title("Frozen-flow check: f_char vs sqrt(mode+1) (should be ~linear)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 4) Show a few example PSDs and the centroid band
plt.figure(figsize=(10, 6))
example_modes = list(used_modes[:6]) if len(used_modes) >= 6 else list(used_modes)

for m in example_modes:
    f, Pxx = modal_psd(res[:, m], fs, nperseg=nperseg, noverlap=noverlap)
    sel = (f >= 0.5) & (f <= 120)
    plt.loglog(f[sel], Pxx[sel], label=f"mode {m} (f_char={f_chars[np.where(used_modes==m)][0]:.1f} Hz)")

plt.axvspan(f_char_min, f_char_max, alpha=0.12, label="centroid band")
if vib_band is not None:
    plt.axvspan(vib_band[0], vib_band[1], alpha=0.10, color='gray', label="vib band excluded")
plt.xlabel("Frequency [Hz]")
plt.ylabel("PSD [arb]")
plt.title("Example modal PSDs (centroid band shown)")
plt.grid(which='both', alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

