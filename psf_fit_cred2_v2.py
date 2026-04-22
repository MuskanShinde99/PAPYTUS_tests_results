#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 11:42:33 2026

@author: muskanshinde
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PSF fitting and comparison between 3PWFS and 4PWFS
Median radial profile + min/max envelope
Author: Muskan Shinde
Date: Oct 26, 2025
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.patches import Circle
from astropy.io import fits
from numpy.fft import fft2, fftshift
from maoppy.instrument import papyrus
from maoppy.psfmodel import Psfao, Turbulent
from maoppy.psffit import psffit
from papylib.image import strehl_ratio, center_cog, compute_cog

# Try importing the polychromatic AO PSF model
try:
    from maoppy.psfmodel import PsfaoPolychromatic
except ImportError:
    print('Warning: PsfaoPolychromatic not found. Using fallback.')
    class PsfaoPolychromatic(Psfao):
        def __init__(self, *args, samp=None, **kwargs):
            super().__init__(*args, samp=np.mean(samp), **kwargs)

#------------------------------------------------------------------------------
# General Parameters
#------------------------------------------------------------------------------
nx = 110                # Crop size [pix]
nb_mode_control = 241
elevation_deg = 80
pix_mas = 70.6               # Pixel scale [mas/pix]
wvl = 1400e-9                # Central wavelength [m]
TELESCOPE_DIAMETER = 1.52    # m
TELESCOPE_OBSTRUCTION = 0.27
DM_D_CALIB = 37.5            # mm
DM_D_SKY = 35.5              # mm
DM_PITCH = 2.5               # mm
DM_NACT = 241
NCPA_ASTIG_NM = 0
NCPA_TREFOIL_NM = 20
rad2arcsec = 180 / np.pi * 3600

#------------------------------------------------------------------------------
# Helper functions
#------------------------------------------------------------------------------
def load_fits(path):
    """Load a FITS cube as float array."""
    with fits.open(path) as f:
        return f[0].data.astype(float)

def get_otf(img):
    """Compute Optical Transfer Function magnitude."""
    return np.abs(fftshift(fft2(fftshift(img))))


def radial_profile_stats(img, center, max_radius=None):
    """
    Compute radial statistics using integer-radius annuli.

    Parameters
    ----------
    img : 2D ndarray
        Input image.
    center : tuple
        (x0, y0) center in pixel coordinates.
    max_radius : int or None
        Maximum radius to compute. If None, uses full image.

    Returns
    -------
    r : 1D ndarray
        Radius bins.
    radial_median : 1D ndarray
        Median value in each annulus.
    radial_min : 1D ndarray
        Minimum value in each annulus.
    radial_max : 1D ndarray
        Maximum value in each annulus.
    """
    y, x = np.indices(img.shape)
    x0, y0 = center
    rr = np.sqrt((x - x0)**2 + (y - y0)**2)
    r_int = rr.astype(int)

    if max_radius is None:
        max_radius = r_int.max()

    r = np.arange(max_radius + 1)
    radial_median = np.full(max_radius + 1, np.nan)
    radial_min = np.full(max_radius + 1, np.nan)
    radial_max = np.full(max_radius + 1, np.nan)

    for i in r:
        mask = (r_int == i)
        if np.any(mask):
            vals = img[mask]
            radial_median[i] = np.median(vals)
            radial_min[i] = np.min(vals)
            radial_max[i] = np.max(vals)

    return r, radial_median, radial_min, radial_max

#------------------------------------------------------------------------------
# Process one PSF (used for both 3s and 4s)
#------------------------------------------------------------------------------
def process_psf(psf_path):
    cube = load_fits(psf_path)
    print('cube', cube.shape)
    img = np.mean(cube, axis=0)[1:-1, 1:-1]
    median_level_mean = np.median(img[:, 0:30])
    #img = img - median_level_mean
    bkg = np.zeros_like(img)

    cx, cy = compute_cog(img, bkg, integer=True)
    print(f"COG center: ({cx:.1f}, {cy:.1f})")

    cube_c = cube[:-2, cy - nx//2:cy + nx//2, cx - nx//2:cx + nx//2]
    print('cube c', cube_c.shape)
    psf_c, bkg_c = center_cog(img, bkg, nx)
    psf_c -= bkg_c

    # Sampling and AO setup
    sampling = rad2arcsec * wvl / TELESCOPE_DIAMETER / (pix_mas * 1e-3)
    papyrus.occ = TELESCOPE_OBSTRUCTION
    nb_act_lin = 1 + DM_D_CALIB / DM_PITCH
    papyrus.Nact = round(
        nb_act_lin * DM_D_SKY / DM_D_CALIB * np.sqrt(nb_mode_control / DM_NACT)
    )

    samp_list = np.array([1, 1.0/1.4, 1.1/1.4, 1.2/1.4, 1.3/1.4]) * sampling

    # Build PSF model
    psfmodel = PsfaoPolychromatic((nx, nx), system=papyrus, samp=samp_list)
    psfparam_guess = [0.09, 1e-4, 0.4, 0.5, 1, 0, 1.5]
    fixed = [False] * 7
    psfmodel.zernike = np.array(
        [0, 0, NCPA_ASTIG_NM, 0, 0, 0, NCPA_TREFOIL_NM]
    ) * 2 * np.pi / (wvl * 1e9)

    # Fit PSF
    out = psffit(psf_c, psfmodel, psfparam_guess, fixed=fixed, max_nfev=30)

    # Compute normalized PSF and Strehl
    psf_norm = psf_c #/ np.sum(psf_c)
    sr = strehl_ratio(psf_norm, sampling)
    sr_fit = np.array(psfmodel.strehlOTF(out.x))
    print(f"Strehl (OTF): {100 * sr:.1f} % | (Fit): {100 * sr_fit:.1f} %")

    # Compute seeing
    r0_zenith = out.x[0] / np.cos(np.pi/2 - elevation_deg * np.pi/180)**(3/5)
    seeing = rad2arcsec * wvl / r0_zenith
    seeing_550 = seeing * (550e-9 / wvl)**(-1/5)
    print(f"Seeing: {seeing_550:.2f}\" (zenith @ 550 nm)")

    return psf_norm, out, psfmodel, sampling

#------------------------------------------------------------------------------
# Paths to data
#------------------------------------------------------------------------------
path_3s = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-27-19/cred2_processed_cropped.fits'
path_4s = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_03-30-43/cred2_processed_cropped.fits'

#------------------------------------------------------------------------------
# Process 3PWFS and 4PWFS PSFs
#------------------------------------------------------------------------------
print("\n--- Processing 3PWFS ---")
psf_norm_3s, out_3s, psfmodel_3s, sampling_3s = process_psf(path_3s)

print("\n--- Processing 4PWFS ---")
psf_norm_4s, out_4s, psfmodel_4s, sampling_4s = process_psf(path_4s)


psf_norm_3s = np.clip(psf_norm_3s, 1e-8, None)
psf_norm_4s = np.clip(psf_norm_4s, 1e-8, None)

#%%
#------------------------------------------------------------------------------
# Compare PSFs
#------------------------------------------------------------------------------

# Centers in cropped coordinates + subpixel correction
center_3s = (nx // 2 + out_3s.dxdy[1], nx // 2 + out_3s.dxdy[0])  # (x, y)
center_4s = (nx // 2 + out_4s.dxdy[1], nx // 2 + out_4s.dxdy[0])  # (x, y)

# Normalize each PSF to its own peak
img_3s = psf_norm_3s / np.max(psf_norm_3s)
img_4s = psf_norm_4s / np.max(psf_norm_4s)

#------------------------------------------------------------------------------
# Plot PSFs in lambda/D units
#------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

vmin = 1e-4
vmax = 1

pix_per_lambdaD = 2.69
half_size_ld = (nx / 2) / pix_per_lambdaD

ao_cutoff_pix = 15 / 2 * sampling_3s
ao_cutoff_ld = ao_cutoff_pix / sampling_3s

extent_ld = [-half_size_ld, half_size_ld, -half_size_ld, half_size_ld]

# --- 3PWFS ---
im1 = axes[0].imshow(
    img_3s,
    origin='lower',
    norm=LogNorm(vmin=vmin, vmax=vmax),
    extent=extent_ld,
    aspect='equal'
)
axes[0].set_title('umPWFS PSF', fontsize=14)
axes[0].set_xlabel(r'[$\lambda/D$]')
axes[0].set_ylabel(r'[$\lambda/D$]')

circle_3s = Circle(
    (0, 0),
    ao_cutoff_ld,
    edgecolor='white',
    facecolor='none',
    linestyle='--',
    linewidth=1.5,
    alpha=0.9
)
axes[0].add_patch(circle_3s)
axes[0].text(
    0,
    ao_cutoff_ld * 1.05,
    'DM cutoff',
    color='white',
    ha='center',
    va='bottom',
    fontsize=10
)

cbar1 = plt.colorbar(im1, ax=axes[0], fraction=0.046)
cbar1.set_label('Normalized flux', fontsize=12)

# --- 4PWFS ---
im2 = axes[1].imshow(
    img_4s,
    origin='lower',
    norm=LogNorm(vmin=vmin, vmax=vmax),
    extent=extent_ld,
    aspect='equal'
)
axes[1].set_title('mPWFS PSF', fontsize=14)
axes[1].set_xlabel(r'[$\lambda/D$]')
axes[1].set_ylabel(r'[$\lambda/D$]')

circle_4s = Circle(
    (0, 0),
    ao_cutoff_ld,
    edgecolor='white',
    facecolor='none',
    linestyle='--',
    linewidth=1.5,
    alpha=0.9
)
axes[1].add_patch(circle_4s)
axes[1].text(
    0,
    ao_cutoff_ld * 1.05,
    'DM cutoff',
    color='white',
    ha='center',
    va='bottom',
    fontsize=10
)

cbar2 = plt.colorbar(im2, ax=axes[1], fraction=0.046)
cbar2.set_label('Normalized flux', fontsize=12)

for ax in axes:
    ax.set_xlim(-half_size_ld, half_size_ld)
    ax.set_ylim(-half_size_ld, half_size_ld)

plt.tight_layout()

plt.savefig(
    '/Volumes/UNIGE/RISTRETTO/3PWFS_paper/plots/PSFS_5min_obs_cropped.png',
    bbox_inches='tight',
    dpi=300,
    transparent=True
)

plt.show()

print('max 3s', np.max(img_3s))
print('max 4s', np.max(img_4s))
print('AO cutoff radius [lambda/D] =', ao_cutoff_ld)

#%%
#------------------------------------------------------------------------------
# Radial Profiles in lambda/D units (no grid)
#------------------------------------------------------------------------------

plt.figure(figsize=(8, 6))
plt.title('PSF Radial Profiles', fontsize=18, weight='bold')

# Radial statistics
max_radius = 24
r3, med3, min3, max3 = radial_profile_stats(img_3s, center_3s, max_radius=max_radius)
r4, med4, min4, max4 = radial_profile_stats(img_4s, center_4s, max_radius=max_radius)

# Convert x-axis from pixels to lambda/D
pix_per_lambdaD = 2.4
r3_ld = r3 / pix_per_lambdaD
r4_ld = r4 / pix_per_lambdaD

# Replace invalid values by NaN so plotting breaks naturally
med3_plot = med3.copy()
min3_plot = min3.copy()
max3_plot = max3.copy()

med4_plot = med4.copy()
min4_plot = min4.copy()
max4_plot = max4.copy()

invalid3_med = (~np.isfinite(med3_plot)) | (med3_plot <= 0)
invalid4_med = (~np.isfinite(med4_plot)) | (med4_plot <= 0)

invalid3_env = (~np.isfinite(min3_plot)) | (~np.isfinite(max3_plot)) | (min3_plot <= 0) | (max3_plot <= 0)
invalid4_env = (~np.isfinite(min4_plot)) | (~np.isfinite(max4_plot)) | (min4_plot <= 0) | (max4_plot <= 0)

med3_plot[invalid3_med] = np.nan
med4_plot[invalid4_med] = np.nan

min3_plot[invalid3_env] = np.nan
max3_plot[invalid3_env] = np.nan

min4_plot[invalid4_env] = np.nan
max4_plot[invalid4_env] = np.nan

# Colors
colors = {
    '3s': 'green',
    '4s': 'blue'
}

# --- Median curves ---
plt.semilogy(r3_ld, med3_plot, label='umPWFS', color=colors['3s'], linewidth=2.5)
plt.semilogy(r4_ld, med4_plot, label='mPWFS', color=colors['4s'], linewidth=2.5)

# --- Filled envelope ---
plt.fill_between(r3_ld, min3_plot, max3_plot, color=colors['3s'], alpha=0.15)
plt.fill_between(r4_ld, min4_plot, max4_plot, color=colors['4s'], alpha=0.15)

# --- Dotted envelope boundaries ---
plt.semilogy(r3_ld, min3_plot, color=colors['3s'], linestyle=':', linewidth=1.3)
plt.semilogy(r3_ld, max3_plot, color=colors['3s'], linestyle=':', linewidth=1.3)

plt.semilogy(r4_ld, min4_plot, color=colors['4s'], linestyle=':', linewidth=1.3)
plt.semilogy(r4_ld, max4_plot, color=colors['4s'], linestyle=':', linewidth=1.3)

# AO cutoff reference line (in lambda/D)
ao_cutoff_pix = 15 / 2 * sampling_3s
ao_cutoff_ld = ao_cutoff_pix / sampling_3s

plt.axvline(
    ao_cutoff_ld,
    color='k',
    linestyle=':',
    linewidth=1.5,
    label='AO cutoff'
)

# Aesthetics
plt.xlim(0, max_radius / pix_per_lambdaD)
plt.ylim(1e-4, 1)

plt.xlabel(r'Radial distance [$\lambda/D$]', fontsize=16)
plt.ylabel('Normalized intensity', fontsize=16)
plt.legend(fontsize=14)
plt.tick_params(axis='both', which='major', labelsize=13)
plt.tight_layout()
plt.savefig(
    '/Volumes/UNIGE/RISTRETTO/3PWFS_paper/plots/PSFS_radial_profile.png',
    bbox_inches='tight',
    dpi=300,
    transparent=True
)
plt.show()

print("\n✅ Done — both PSFs processed, fitted, and compared.")