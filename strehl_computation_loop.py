
"""
Perform fitting of a science image.
Retrieve Strehl ratio and seeing.

Loops over *all subfolders* in a record root folder.
For each subfolder:
  - reads nb_mode_control from results.toml ("n modes controlled")
  - processes ONLY the camera cube "cred2.fits" (skips everything else)

At the end, prints a per-subfolder summary table with:
subfolder, n_modes_controlled, Strehl(OTF) %, Strehl(fit) %, Seeing_550 (arcsec), N_used, note.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.patches import Circle
from astropy.io import fits
from numpy.fft import fft2, fftshift

from maoppy.utils import circavg
from maoppy.instrument import papyrus
from maoppy.psfmodel import Psfao, Turbulent
from maoppy.psffit import psffit

from papylib.image import strehl_ratio, center_cog, compute_cog, best_coherent_peak, compute_cog_window, center_cog_window
from papylib.image import structured_bkg, otf_diffraction, clean_data
import tomli

try:
    from maoppy.psfmodel import PsfaoPolychromatic
except Exception:
    print('Warning: PsfaoPolychromatic is not available from MAOPPY, create an alias here!')
    class PsfaoPolychromatic(Psfao):
        def __init__(self, *args, samp=None, **kwargs):
            super().__init__(*args, samp=np.mean(samp), **kwargs)


# =========================
# USER PARAMETERS
# =========================
#500Hz
# folders = [
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-33-47',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-34-00',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-36-37',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-36-51',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-37-57',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-38-21',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-40-53',
# ]

#100Hz
# folders = [
#     # 01.10.25
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-27-34',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-27-46',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-33-47',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-34-00',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-49-11',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-48-31',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-10-56',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-11-10',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-12-37',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-13-19',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-27-19',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-30-43',
#     ]

#open loop
folders = [
    '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-32-30',# 3s
    '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-34-14',# 4s
    '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-11-27',# 4s
]

record_folders = [f for f in folders if os.path.isdir(f)]


#record_root = '/Volumes/SanDisk/PAPYRUS_run2/30.09.25/record'  # parent folder containing many recordings
psf_filename = "cred2_processed_cropped.fits"                                    # ONLY file processed per subfolder

# processing options
is_close_loop = False
show_plots = True
max_nfev = 30

# cropping / instrument params
nx = 100                         # crop size (pixels)
elevation_deg = 90               # star elevation [deg]
pix_mas = 70.6                   # pixel scale [milli-arcsec / pix]

# fixed parameters
wvl = 1400e-9                    # central wavelength [m]
DM_D_CALIB = 37.5                # mm
DM_D_SKY = 35.5                  # mm
DM_PITCH = 2.5                   # mm
DM_NACT = 241
TELESCOPE_OBSTRUCTION = 0.27
TELESCOPE_DIAMETER = 1.52        # m
NCPA_ASTIG_NM = 0
NCPA_TREFOIL_NM = 0

rad2arcsec = 180/np.pi * 3600


# =========================
# HELPERS
# =========================
def load_fits_float(pth: str) -> np.ndarray:
    """Load FITS into float ndarray."""
    with fits.open(pth) as f:
        return f[0].data.astype(float)

def get_otf(img: np.ndarray) -> np.ndarray:
    return np.abs(fftshift(fft2(fftshift(img))))

def safe_list_subfolders(root: str):
    return sorted([
        os.path.join(root, d)
        for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    ])


def read_nb_mode_control(folder_path: str, default: int = 170) -> int:
    toml_path = os.path.join(folder_path, "results.toml")
    if not os.path.exists(toml_path):
        return default

    with open(toml_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            k, v = line.split("=", 1)
            k = k.strip()
            if k != "n modes controlled":
                continue

            v = v.strip().strip('"').strip("'")
            v_norm = v.lower().replace(" ", "")
            if v == "" or v_norm in ("none", "-none"):
                return 0

            try:
                return int(float(v))
            except Exception:
                return default

    return default




def print_table(summary_rows):
    print('\n' + '='*120)
    print('SUMMARY (per subfolder) — cred2.fits only')
    print('='*120)

    header = (
        "subfolder".ljust(30) + "  "
        "n_modes".rjust(7) + "  "
        "Strehl OTF [%]".rjust(14) + "  "
        "Strehl fit [%]".rjust(14) + "  "
        'Seeing@550 [" ]'.rjust(14) + "  "
        "N".rjust(3) + "  note"
    )
    print(header)
    print('-'*len(header))

    def fmt(x, w=14):
        return f"{x:>{w}.2f}" if np.isfinite(x) else f"{'nan':>{w}s}"

    for r in summary_rows:
        sub = str(r["subfolder"])[:30]
        nm = r["n_modes_controlled"]
        s_otf = r["strehl_otf_%"]
        s_fit = r["strehl_fit_%"]
        see = r["seeing_550_arcsec"]
        n = r["n_files_used"]
        note = r.get("note", "")

        line = (
            f"{sub:30s}  "
            f"{nm:7d}  "
            f"{fmt(s_otf, 14)}  "
            f"{fmt(s_fit, 14)}  "
            f"{fmt(see, 14)}  "
            f"{n:>3d}  "
            f"{note}"
        )
        print(line)


# =========================
# MAIN LOOP
# =========================
summary_rows = []

#record_folders = safe_list_subfolders(record_root)
if len(record_folders) == 0:
    raise RuntimeError(f'No subfolders found')

for folder_path in record_folders:
    folder_name = os.path.basename(folder_path.rstrip('/'))

    nb_mode_control = read_nb_mode_control(folder_path, default=170)

    psf_path = os.path.join(folder_path, psf_filename)
    if not os.path.exists(psf_path):
        print(f'[SKIP] {folder_name}: missing {psf_filename}')
        summary_rows.append({
            "subfolder": folder_name,
            "n_modes_controlled": nb_mode_control,
            "strehl_otf_%": np.nan,
            "strehl_fit_%": np.nan,
            "seeing_550_arcsec": np.nan,
            "n_files_used": 0,
            "note": f"missing {psf_filename}"
        })
        continue

    print('\n' + '='*90)
    print(f'Folder: {folder_name} | n_modes_controlled={nb_mode_control}')
    print('='*90)
    print(f'  -> processing: {psf_filename}')

    strehl_otf_list = []
    strehl_fit_list = []
    seeing550_list = []
    n_used = 0
    note = ""

    try:
        # ---- LOAD cube ----
        cube = load_fits_float(psf_path)
        #cube[:, 26, 436] = 0

        # Require 2D/3D; promote 2D to a 1-frame cube
        if cube.ndim < 2:
            raise ValueError(f"cred2.fits is not an image/cube (ndim={cube.ndim})")
        if cube.ndim == 2:
            cube = cube[None, :, :]

        if (not np.isfinite(cube).any()) or (np.nanmax(np.abs(cube)) <= 0):
            raise ValueError("cube is empty/zero")

        # ---- Build science image (variance) ----
        img = np.mean(cube, axis=0)[1:-1,1:-1]
        bkg = structured_bkg(img)
        
        # img = np.nanvar(cube, axis=0)[1:-1, 1:-1]
        # bkg = np.zeros_like(img)

        if (not np.isfinite(img).any()) or (np.nanmax(img) <= 0):
            raise ValueError("variance image is empty/zero")

        max_val = float(np.nanmax(img))
        max_pos = np.unravel_index(int(np.nanargmax(img)), img.shape)
        print(f"     Max: {max_val:.3f} @ (y,x)={max_pos}")

        if show_plots:
            plt.figure()
            plt.imshow(img - bkg)
            plt.title(f'{folder_name} / {psf_filename} : img - bkg')
            plt.colorbar()
            plt.show()
            
        # # ---- COG + bounds check ----
        # cx, cy = compute_cog(img, bkg, integer=True)
        # if not (np.isfinite(cx) and np.isfinite(cy)):
        #     raise ValueError("COG returned NaN/inf")


        # print(f"     COG: (cx,cy)=({cx},{cy})")

        # # ---- Center + crop ----
        # psf_c, bkg_c = center_cog(img, bkg, nx)

        # if psf_c.shape != (nx, nx):
        #     raise ValueError(f"center_cog returned shape {psf_c.shape}, expected {(nx,nx)}")

        
        
        # 1) coherent peak instead of argmax
        img0 = img - bkg
        peak = best_coherent_peak(img0, r=4)
        if peak is None:
            raise RuntimeError("No coherent peak found")
        
        x0, y0 = peak
        
        # 2) windowed CoG
        cx, cy = compute_cog_window(img, bkg, x0, y0, r=4, integer=True)
        if not (np.isfinite(cx) and np.isfinite(cy)):
            raise ValueError("COG returned NaN/inf")
            
        print(f"     COG: (cx,cy)=({cx},{cy})")

        # 3) center around CoG
        psf_c, bkg_c = center_cog_window(img, bkg, nx)
        
        if psf_c.shape != (nx, nx):
            raise ValueError(f"center_cog returned shape {psf_c.shape}, expected {(nx,nx)}")

        if show_plots:
            plt.figure()
            plt.plot(cx, cy, "rx", markersize=12, markeredgewidth=2)
            plt.imshow(img)
            plt.title(f'{folder_name} / {psf_filename} : psf_c')
            plt.colorbar()
            plt.show()

        psf_c = psf_c - bkg_c

        # ---- Sampling ----
        sampling = rad2arcsec * wvl / TELESCOPE_DIAMETER / (pix_mas * 1e-3)
        papyrus.occ = TELESCOPE_OBSTRUCTION

        # ---- Set Nact from nb_mode_control ----
        nb_act_lin = 1 + DM_D_CALIB / DM_PITCH
        papyrus.Nact = 15#round(nb_act_lin * DM_D_SKY / DM_D_CALIB * np.sqrt(nb_mode_control / DM_NACT))

        # ---- Fit ----
        weights = None
        samp_list = np.array([1, 1.0/1.4, 1.1/1.4, 1.2/1.4, 1.3/1.4]) * sampling

        if is_close_loop:
            psfmodel = PsfaoPolychromatic((nx, nx), system=papyrus, samp=samp_list)
            psfparam_guess = [0.09, 1e-4, 0.4, 0.5, 1, 0, 1.5]
            fixed = [False] * 7
        else:
            psfmodel = Turbulent((nx, nx), system=papyrus, samp=sampling)
            psfparam_guess = [0.09, 30]
            fixed = [False] * 2

        psfmodel.zernike = np.array([0, 0, NCPA_ASTIG_NM, 0, 0, 0, NCPA_TREFOIL_NM]) * 2*np.pi/(wvl*1e9)

        out = psffit(psf_c, psfmodel, psfparam_guess, weights=weights, fixed=fixed, max_nfev=max_nfev)

        # ---- OTF / Strehl ----
        otf_fit_avg = circavg(get_otf(out.psf), center=(nx//2, nx//2))
        psf_norm = (psf_c - out.flux_bck[1]) / out.flux_bck[0]
        otf_avg = circavg(get_otf(psf_norm), center=(nx//2, nx//2))

        sr_otf = float(strehl_ratio(psf_norm, sampling))
        sr_fit = float(np.ravel(np.array(psfmodel.strehlOTF(out.x)))[0])

        otf_diff = get_otf(psfmodel.psfDiffraction)
        otf_diff_avg = circavg(otf_diff, center=(nx//2, nx//2))

        # ---- Seeing ----
        r0_zenith = out.x[0] / np.cos(np.pi/2 - elevation_deg*np.pi/180)**(3/5)
        seeing = rad2arcsec * wvl / r0_zenith
        seeing_550 = float(seeing * (550e-9 / wvl)**(-1/5))

        strehl_otf_list.append(sr_otf)
        strehl_fit_list.append(sr_fit)
        seeing550_list.append(seeing_550)
        n_used = 1

        print(f"     Strehl (OTF): {100*sr_otf:.2f} %")
        print(f"     Strehl (fit): {100*sr_fit:.2f} %")
        print(f"     Seeing@550nm: {seeing_550:.2f} \" (zenith)")

        # ---- Plots (unchanged) ----
        if show_plots:
            pix_scale = wvl / TELESCOPE_DIAMETER / sampling
            axis = np.linspace(-nx//2, nx//2, nx) * pix_scale * rad2arcsec

            def setplt(tab, cmap='Spectral_r', norm=LogNorm(vmin=1e-3, vmax=1)):
                dx, dy = out.dxdy * pix_scale * rad2arcsec
                maxi = np.max(psf_norm)
                im1 = plt.imshow(tab/maxi, norm=norm, cmap=cmap,
                                 extent=[axis[0], axis[-1], axis[0], axis[-1]])
                plt.colorbar(im1, fraction=0.046, pad=0.04)
                corr_zone = Circle([dx, -dy],
                                   wvl/TELESCOPE_DIAMETER * papyrus.Nact/2 * rad2arcsec,
                                   fc='none', ec='k', ls=':')
                plt.gca().add_artist(corr_zone)
                plt.xlabel('[arcsec]')
                hfov = 2
                plt.xlim(-hfov + dx, hfov + dx)
                plt.ylim(-hfov - dy, hfov - dy)

            plt.figure(1, figsize=(14, 8))
            plt.clf()

            plt.subplot(231)
            plt.title('data')
            setplt(psf_norm)

            plt.subplot(232)
            plt.title('fit')
            setplt(out.psf)

            plt.subplot(233)
            plt.title('fit - data')
            setplt(out.psf - psf_norm, cmap='RdBu',
                  norm=SymLogNorm(1e-3, vmin=-1, vmax=1))

            plt.subplot(234)
            plt.title('PSF')
            cxcy = (nx//2 + out.dxdy[1], nx//2 + out.dxdy[0])
            maxi = psfmodel.psfDiffraction.max()
            plt.semilogy(circavg(psfmodel.psfDiffraction/maxi, center=(nx//2, nx//2)),
                         label='diffrac.', c='k')
            plt.semilogy(circavg(psf_norm/maxi, center=cxcy), label='data')
            plt.semilogy(circavg(out.psf/maxi, center=cxcy), label='fit')
            plt.axhline(out.flux_bck[1]/out.flux_bck[0], c='C1', ls='--', label='bck fit')
            plt.axvline(papyrus.Nact/2*sampling, c='k', ls=':', label='AO')
            plt.grid()
            plt.xlim(0, 70)
            plt.ylim(1e-5, 1)
            plt.xlabel('Position [pix]')
            plt.legend()

            plt.subplot(235)
            plt.title('OTF')
            plt.loglog(otf_diff_avg, label='diffrac.', c='k')
            plt.loglog(otf_avg, label='data')
            plt.loglog(otf_fit_avg, label='fit')
            plt.xlabel('Frequency [1/pix]')
            plt.ylim(1e-4, 2)
            plt.xlim(right=nx//2)
            plt.grid()
            plt.legend()

            plt.subplot(236)
            plt.text(
                0, 0.1,
                'Strehl(max) : %.2f %%\n\nWVL : %s um \n\nStrehl(fit) : %.2f %%\n\nSeeing : %.2f \"'
                % (100*sr_otf, wvl*samp_list/sampling*1e6, 100*sr_fit, seeing_550),
                size=20
            )
            plt.axis('off')
            plt.tight_layout()
            plt.show()

    except Exception as e:
        note = repr(e)
        print(f"     [ERROR] {folder_name} / {psf_filename}: {note}")

    # ---- Per-folder summary ----
    if n_used == 0:
        summary_rows.append({
            "subfolder": folder_name,
            "n_modes_controlled": nb_mode_control,
            "strehl_otf_%": np.nan,
            "strehl_fit_%": np.nan,
            "seeing_550_arcsec": np.nan,
            "n_files_used": 0,
            "note": note if note else "failed"
        })
    else:
        summary_rows.append({
            "subfolder": folder_name,
            "n_modes_controlled": nb_mode_control,
            "strehl_otf_%": 100*np.nanmean(strehl_otf_list),
            "strehl_fit_%": 100*np.nanmean(strehl_fit_list),
            "seeing_550_arcsec": np.nanmean(seeing550_list),
            "n_files_used": 1,
            "note": ""
        })


# =========================
# PRINT SUMMARY TABLE
# =========================
print_table(summary_rows)

#%%
#Optional: save CSV summary next to record_root
import csv
csv_path = os.path.join(record_root, "summary_strehl_seeing_cred2.csv")
with open(csv_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    w.writeheader()
    w.writerows(summary_rows)
print(f"\nWrote: {csv_path}")

