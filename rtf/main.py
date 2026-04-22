import astropy.io.fits as fits
import numpy as np
import control as ct
from matplotlib import pyplot as plt
import os

#folder = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-30-43' #4s
folder = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-27-19' #3s



def G_tf(delay, fs):
    delay_ceil = int(np.ceil(delay))
    delay_frac, _ = np.modf(delay)
    den = np.zeros(delay_ceil+1)
    den[0] = 1
    if delay_frac != 0.:
        num = np.array([1-delay_frac, delay_frac])
    else:
        num = np.array([1])
    return ct.tf(num, den, 1/fs)


def compute_frequency_mag_welch(data, fft_size, fs):
    if data.ndim == 1:
        data = data[:, np.newaxis]

    n_modes = data.shape[1]

    window_size = fft_size

    n_frames = (data.shape[0] - window_size) // (fft_size // 2) + 1
    spectrogram = np.zeros((fft_size // 2 + 1, n_frames, n_modes))

    window = np.hamming(window_size)

    for mode in range(n_modes):
        for i in range(n_frames):

            start_idx = i * (fft_size // 2)  # Overlap by 50%
            data_w = data[start_idx:start_idx + window_size, mode]
            data_w = data_w * window
            fft_result = np.fft.rfft(data_w)
            psd_w = (np.abs(fft_result)) ** 2 / \
                (fft_size * np.mean(window ** 2))
            psd_w[1:-1] *= 2  # Double non-DC, non-Nyquist components
            spectrogram[:, i, mode] = psd_w

    avg_psd = np.mean(spectrogram, axis=1).squeeze()
    magnitude_spectrum = np.sqrt(avg_psd)
    f = np.fft.rfftfreq(fft_size, d=1/fs)
    f[-1] *= 0.9999
    return magnitude_spectrum, f, spectrogram


def pol_reconstruct(command, measurement, delay):
    delay_floor = int(np.floor(delay))
    delay_ceil = int(np.ceil(delay))
    delay_frac,_ = np.modf(delay)
    if delay_ceil == delay_floor:
        pol = measurement[delay_ceil:, :] + command[:-delay_ceil,:]
    else:
        pol = measurement[delay_ceil:, :] + (1 - delay_frac) * command[1:-delay_floor, :] + delay_frac * command[:-delay_ceil,:]
    return pol


# def pol_reconstruct(command, measurement, delay):
#     delay_floor = int(np.floor(delay))
#     delay_ceil = int(np.ceil(delay))
#     delay_frac,_ = np.modf(delay)
#     if delay_ceil == delay_floor:
#         pol = measurement[delay_ceil:, :] + command[delay_ceil:,:]
#     else:
#         pol = measurement[delay_ceil:, :] + command[delay_ceil:,:]
#     return pol



# PARAMETERS TO ADAPT
fs = 1000  # sampling frequency [Hz]
gain = 0.5 # integrator gain
delay = 1. # delay in number of frames
n_fft = 1000  # number of fft bins

# theorectical case
K = ct.tf(np.array([gain, 0]), np.array([1, -0.99]), 1/fs)  # controler
G = G_tf(delay, fs)  # wfs
S = ct.feedback(1, G * K) #transfer function

# Load wfs measuremnets and residuals
res = fits.getdata(os.path.join(folder, 'modes_in.fits')) # measurement of the wfs / residuals
command = fits.getdata(os.path.join(folder, 'modes_out.fits')) #commands sent to the DM 

pol = pol_reconstruct(command, res, delay) # pseudo open loop = measurement + previous command


mode_number = 5

# select a mode
pol_m = pol[:, mode_number]
res_m = res[:, mode_number]

# transfer functions 
res_fft_mag, f, _ = compute_frequency_mag_welch(res_m, n_fft, fs)
pol_fft_mag, f, _ = compute_frequency_mag_welch(pol_m, n_fft, fs)
S_measured = res_fft_mag/ pol_fft_mag

S_freqresp = np.abs(ct.frequency_response(S, 2 * np.pi * f.squeeze()).frdata.squeeze())
K_freqresp = np.abs(ct.frequency_response(K, 2 * np.pi * f.squeeze()).frdata.squeeze())

# plotting
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# PSD
axes[0].loglog(f, res_fft_mag, label='residual')
axes[0].loglog(f, pol_fft_mag, label='pseudo open loop')
axes[0].set_title(f'PSD')
axes[0].set_xlabel('Frequency [Hz]')
axes[0].set_ylabel('Magnitude')
axes[0].legend()

# Rejection function
axes[1].loglog(f, S_measured, label='measured')
axes[1].loglog(f, S_freqresp, label='theoretical')
axes[1].set_title(f'Rejection function')
axes[1].set_xlabel('Frequency [Hz]')
axes[1].set_ylabel('Magnitude')
axes[1].legend()

plt.suptitle( f'KL mode {mode_number} gain {gain}')
plt.tight_layout()
plt.show()

#%%

import numpy as np
import matplotlib.pyplot as plt
import os

# --- Folders ---
folder_4s = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-30-43'  # 4s → mPWFS
folder_3s = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-27-19'  # 3s → umPWFS

# --- Config ---
configs = {
    "mPWFS": {"folder": folder_4s, "fs": 500, "delay": 2},
    "umPWFS": {"folder": folder_3s, "fs": 1000, "delay": 1.2},
}

gains_to_plot = [0.3, 0.4, 0.5, 0.6, 0.7]
n_fft = 1000
mode_number = 9

# --- Plot ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

for ax, (label, cfg) in zip(axes, configs.items()):

    folder = cfg["folder"]
    fs = cfg["fs"]
    delay = cfg["delay"]

    # --- Load data ---
    res = fits.getdata(os.path.join(folder, 'modes_in.fits'))
    command = fits.getdata(os.path.join(folder, 'modes_out.fits'))

    pol = pol_reconstruct(command, res, delay)

    # --- Select mode ---
    pol_m = pol[:, mode_number]
    res_m = res[:, mode_number]

    # --- Measured RTF ---
    res_fft_mag, f, _ = compute_frequency_mag_welch(res_m, n_fft, fs)
    pol_fft_mag, f, _ = compute_frequency_mag_welch(pol_m, n_fft, fs)
    S_measured = res_fft_mag / pol_fft_mag

    # --- Plot measured ---
    ax.loglog(f, S_measured, color='k', lw=2, label='measured')

    # --- Theoretical curves ---
    for gain in gains_to_plot:
        K = ct.tf([gain, 0], [1, -0.99], 1/fs)
        G = G_tf(delay, fs)
        S = ct.feedback(1, G * K)

        S_freqresp = np.abs(
            ct.frequency_response(S, 2 * np.pi * f).frdata.squeeze()
        )

        ax.loglog(f, S_freqresp, '--', label=f'g={gain:.1f}')

    ax.set_title(label)
    ax.set_xlabel('Frequency [Hz]')

# --- Shared y label ---
axes[0].set_ylabel('Rejection')

# --- Legend only once ---
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig('/Volumes/UNIGE/RISTRETTO/PAPYTUS_tests_results/rtf/rtf_multiple_gains_3s_4s.png', dpi=300, bbox_inches='tight')
plt.show()

#%%

import numpy as np
from scipy.ndimage import percentile_filter

def compute_gain_cost_single_mode(gain, pol, res, fs, delay, n_fft, mode, fmin=10, fmax=80):
    K = ct.tf([gain, 0], [1, -0.99], 1/fs)
    G = G_tf(delay, fs)
    S = ct.feedback(1, G * K)

    pol_m = pol[:, mode]
    res_m = res[:, mode]

    res_fft, f, _ = compute_frequency_mag_welch(res_m, n_fft, fs)
    pol_fft, _, _ = compute_frequency_mag_welch(pol_m, n_fft, fs)

    eps = 1e-12
    valid = pol_fft > eps

    S_meas = np.full_like(res_fft, np.nan, dtype=float)
    S_meas[valid] = res_fft[valid] / pol_fft[valid]

    S_theo = np.abs(
        ct.frequency_response(S, 2 * np.pi * f).frdata.squeeze()
    )

    mask = (f > fmin) & (f < fmax) & np.isfinite(S_meas) & (S_meas > eps)

    log_meas = np.log10(S_meas[mask])
    log_theo = np.log10(S_theo[mask])
    
    # estimate lower envelope of measured curve
    #floor_meas = percentile_filter(log_meas, percentile=15, size=11, mode='nearest')
    
    diff = log_meas - log_theo
    #J = np.mean(diff**2)
    J = np.percentile(diff**2, 80)
    
    return J
    


gains = np.arange(0.0, 1.0, 0.005)

best_gains = []
all_costs = []

n_modes = 170  # or pol.shape[1]

for mode in range(n_modes):
    costs_mode = [
        compute_gain_cost_single_mode(g, pol, res, fs, delay, n_fft, mode, fmin=10, fmax=80)
        for g in gains
    ]

    best_gain_mode = gains[np.argmin(costs_mode)]

    best_gains.append(best_gain_mode)
    all_costs.append(costs_mode)

    print(f"Mode {mode}: optimal gain = {best_gain_mode:.3f}")

#%%

from pathlib import Path
import numpy as np

datetime_str = Path(folder).name
pyr_type = "3s"

base = Path("/Volumes/UNIGE/RISTRETTO/PAPYTUS_tests_results/rtf") / f"estimated_gains_{pyr_type}_{datetime_str}"

# save data
np.save(base.with_suffix(".npy"), np.array(best_gains))

# plot
plt.figure(figsize=(8,5))
plt.plot(range(n_modes), best_gains, 'o-')
plt.xlabel('KL mode')
plt.ylabel('Estimated gain')
plt.ylim(0.4, 0.6)

# save figure
plt.savefig(base.with_suffix(".png"), dpi=300, bbox_inches='tight')

plt.show()

#%%

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --- Paths ---
base_dir = Path("/Volumes/UNIGE/RISTRETTO/PAPYTUS_tests_results/rtf")

file_3s = base_dir / "estimated_gains_3s_2025-10-02_03-27-19.npy"
file_4s = base_dir / "estimated_gains_4s_2025-10-02_03-30-43.npy"

# --- Load ---
gains_3s = np.load(file_3s)  # umPWFS
gains_4s = np.load(file_4s)  # mPWFS

n_modes = len(gains_3s)

plt.figure(figsize=(7,5))

plt.plot(gains_4s, 'o-', color='blue', label='mPWFS')
plt.plot(gains_3s, 'o-', color='green', label='umPWFS')

plt.xlabel("KL mode")
plt.ylabel("Estimated gain")
plt.ylim(0.45, 0.55)  # tighter range → more informative
plt.legend()

plt.tight_layout()
plt.savefig('/Volumes/UNIGE/RISTRETTO/PAPYTUS_tests_results/rtf/estimated_gain_from_rtf.png', dpi=300, bbox_inches='tight')

plt.show()