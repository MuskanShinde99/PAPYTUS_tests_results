"""
Perform fitting of a science image.
Retrieve Strehl ratio and seeing.
"""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.patches import Circle
import numpy as np
from astropy.io import fits
from numpy.fft import fft2, fftshift, fft, ifft, ifftshift
from maoppy.utils import circavg
from maoppy.instrument import papyrus
from maoppy.psfmodel import Psfao, Turbulent
from maoppy.psffit import psffit
from scipy.signal import welch
from papylib.image import strehl_ratio, center_cog, compute_cog, best_coherent_peak, compute_cog_window, center_cog_window
from papylib.image import structured_bkg, otf_diffraction, clean_data

import os
#from aoerror.variance import var_fitting, var_temporal

try:
    from maoppy.psfmodel import PsfaoPolychromatic
except:
    print('Warning: PsfaoPolychromatic is not available from MAOPPY, create an alias here!')
    class PsfaoPolychromatic(Psfao):
        def __init__(self, *args, samp=None, **kwargs):
            super().__init__(*args, samp=np.mean(samp), **kwargs)

#%% PARAMETERS
# path = r'C:\Users\rfetick\Documents\papyrus\AIT OHP\2025-03-04\\'
# bkg_name = 'bkg.npy'
# psf_name = 'psf_calib_1550.npy'

# path = r'C:\Users\rfetick\Documents\papyrus\AIT OHP\2025-03-05\\'
# bkg_name = 'cred3Avg6.npy'
# psf_name = 'cred3Avg15.npy'

# path = '/Users/muskanshinde/Downloads/RISTRETTO Sept29-Oct3 PSFs/2025-10-03'
# psf_name = 'Mirach_4s_closed_loop2-OL-2025-10-02T02_51_47-Cube.fits'

#500Hz
# folders = [
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-33-47',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-34-00',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-36-37',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-36-51',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-37-57',# 3s
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-38-21',
#     '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-40-53',# 3s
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


path_plot = '/Volumes/UNIGE/RISTRETTO/PAPYTUS_tests_results/PSF_fitting'
path = '/Volumes/SanDisk/PAPYRUS_run2/01.10.25/record/2025-10-02_02-32-30'
folder_name = os.path.basename(path)
psf_name ='cred2_processed_cropped.fits'

all_psf = [f for f in os.listdir(path) if f.endswith('.fits')]
all_cog_maj = []
all_cog_min = []
all_theta = []
all_sr = []
all_seeing = []
all_po4ao = []

for psf_name in all_psf:

    is_close_loop = False
    save_png = True

    nx = 100 # number of pixels for cropping
    nb_mode_control = 100
    elevation_deg = 90 # star elevation
    pix_mas = 70.6 # pixel size [milli-arcsec]
    

    #%% FIXED PARAMETERS
    wvl = 1400e-9 # central wavelength
    
    DM_D_CALIB = 37.5 # mm
    DM_D_SKY = 35.5 # mm
    DM_PITCH = 2.5 # mm
    DM_NACT = 241
    
    TELESCOPE_OBSTRUCTION = 0.27
    TELESCOPE_DIAMETER = 1.52 # m
    
    NCPA_ASTIG_NM = 100 * 0
    NCPA_TREFOIL_NM = 0 #20
    


    #%% LOAD DATA
    def load(pth):
        if pth.endswith('.npy'):
            return np.load(pth)
        elif pth.endswith('.fits'):
            f = fits.open(pth)
            d = f[0].data * 1.0 # make float
            f.close()
            return d
        else:
            raise ValueError('Unknown file format')
    
    cube = load(os.path.join(path, 'cred2_processed_cropped.fits'))
    #cube[:, 26, 436] = 0

    # bkg = cube[-1,...][1:-1,1:-1]
    #img = np.mean(cube[:-2,...], axis=0)[1:-1,1:-1]
    
    img = np.mean(cube, axis=0)[1:-1,1:-1]
    bkg = structured_bkg(img)
    
    # img = np.var(cube, axis=0)[1:-1,1:-1]
    # bkg = np.zeros_like(img)
    
    
    max_val = np.max(img)
    max_pos = np.unravel_index(np.argmax(img), img.shape)
    
    print(f"Max pixel value: {max_val:.3f}")
    print(f"Max pixel location (y, x): {max_pos}")
        
    # plt.figure()
    # plt.imshow(bkg)
    # plt.colorbar()
    # plt.title('bkg')
    # plt.show()
    
    # plt.figure()
    # plt.imshow(img-bkg)
    # plt.title('img - bkg')
    # plt.colorbar()
    # plt.show()
   
    #%% DEFINITIONS
    rad2arcsec = 180/np.pi * 3600
    
    def get_otf(img):
        return np.abs(fftshift(fft2(fftshift(img))))
    


    #%% Process PSF
    
    # cx, cy = compute_cog(img, bkg, integer=True)
    # print(cx,cy)
    # psf_c, bkg_c = center_cog(img, bkg, nx)
    
    #making centering better and unimpacted by hot pixels

    # 1) coherent peak instead of argmax
    img0 = img - bkg
    peak = best_coherent_peak(img0, r=4)
    if peak is None:
        raise RuntimeError("No coherent peak found")
    
    x0, y0 = peak
    
    print(x0, y0)
    
    # 2) windowed CoG
    cx, cy = compute_cog_window(img, bkg, x0, y0, r=4, integer=True)
    

    plt.figure()
    plt.imshow(img - bkg, origin="upper")
    plt.plot(cx, cy, "rx", markersize=12, markeredgewidth=2)  # red X at (cx, cy)
    plt.title("img - bkg (CoG in red)")
    plt.colorbar()
    plt.show()
 
#%%       
        
    # 3) crop cube
    cube_c = cube[:-2, cy-nx//2:cy+nx//2, cx-nx//2:cx+nx//2]
    
    # 2) center around CoG
    psf_c, bkg_c = center_cog_window(img, bkg, nx)

    
    plt.figure()
    plt.imshow(psf_c)
    plt.title('psf_c')
    plt.colorbar()
    plt.show()
    
    psf_c = psf_c - bkg_c
    
#%%    
    if psf_c.shape == (nx,nx):
    
        #% ADAPT SKY or CALIB
        sampling = rad2arcsec * wvl/TELESCOPE_DIAMETER /(pix_mas*1e-3) # camera sampling at the observation wavelength
        papyrus.occ = TELESCOPE_OBSTRUCTION
        
        #% FIT with MODEL
        nb_act_lin = 1 + DM_D_CALIB/DM_PITCH
        papyrus.Nact = 15#round(nb_act_lin * DM_D_SKY/DM_D_CALIB * np.sqrt(nb_mode_control/DM_NACT))
        
        ron = 10
        weights = None # 1/(gaussian_filter(psf_c, 2)+ron**2)
        
        samp_list = np.array([1, 1.0/1.4, 1.1/1.4, 1.2/1.4, 1.3/1.4]) * sampling
        
        if is_close_loop:
            psfmodel = PsfaoPolychromatic((nx,nx), system=papyrus, samp=samp_list)
            psfparam_guess = [0.09, 1e-4, 0.4, 0.5, 1, 0, 1.5]
            fixed = [False, ]*7
        else:
            psfmodel = Turbulent((nx,nx), system=papyrus, samp=sampling)
            psfparam_guess = [0.09, 30]
            fixed = [False, ]*2
            print('open loop')
        
        
        psfmodel.zernike = np.array([0, 0, NCPA_ASTIG_NM, 0, 0, 0, NCPA_TREFOIL_NM]) * 2*np.pi/(wvl*1e9)
        out = psffit(psf_c, psfmodel, psfparam_guess, weights=weights, fixed=fixed, max_nfev=30)
        otf_fit_avg = circavg(get_otf(out.psf), center=(nx//2,nx//2))
        
        #% COMPUTE OTF and STREHL
        psf_norm = (psf_c-out.flux_bck[1])/out.flux_bck[0]
        
        otf_avg = circavg(get_otf(psf_norm), center=(nx//2,nx//2))
        sr = strehl_ratio(psf_norm, sampling)
        otf_diff = get_otf(psfmodel.psfDiffraction)
        otf_diff_avg = circavg(otf_diff, center=(nx//2,nx//2))
        
        #% PRINT
        r0_zenith = out.x[0]/np.cos(np.pi/2-elevation_deg*np.pi/180)**(3/5)
        seeing = rad2arcsec*wvl/r0_zenith
        seeing_550 = seeing * (550e-9/wvl)**(-1/5)
        sr_psfao = np.array(psfmodel.strehlOTF(out.x))
        print('Strehl : %.1f %% (from OTF)'%(100*sr))
        print('Strehl : %s %% (from fit)'%(100*sr_psfao))
        print('Seeing : %.1f \" (zenith @ %u nm)'%(seeing_550,550))
        
        #% PLOT
        pix_scale = wvl/ TELESCOPE_DIAMETER / sampling
        axis = np.linspace(-nx//2, nx//2, nx) * pix_scale * rad2arcsec
        
        def setplt(tab, cmap = 'Spectral_r', norm = LogNorm(vmin=1e-3, vmax=1)):
            dx,dy = out.dxdy * pix_scale * rad2arcsec
            maxi = np.max(psf_norm)
            im1 = plt.imshow(tab/maxi, norm=norm, cmap=cmap, extent=[axis[0],axis[-1],axis[0],axis[-1]])
            plt.colorbar(im1, fraction=0.046, pad=0.04)
            corr_zone = Circle([dx,-dy], wvl/TELESCOPE_DIAMETER*papyrus.Nact/2*rad2arcsec, fc='none', ec='k', ls=':')
            plt.gca().add_artist(corr_zone)
            plt.xlabel('[arcsec]')
            hfov = 2
            plt.xlim(-hfov+dx, hfov+dx)
            plt.ylim(-hfov-dy, hfov-dy)
            
        
        plt.figure(1, figsize=(14,8))
        plt.clf()
        
        plt.subplot(231)
        plt.title('data')
        setplt(psf_norm)
        
        plt.subplot(232)
        plt.title('fit')
        setplt(out.psf)
        
        plt.subplot(233)
        plt.title('fit - data')
        setplt(out.psf-psf_norm, cmap='RdBu', norm=SymLogNorm(1e-3, vmin=-1, vmax=1))
        
        plt.subplot(234)
        plt.title('PSF')
        cxcy = (nx//2 + out.dxdy[1], nx//2 + out.dxdy[0])
        maxi = psfmodel.psfDiffraction.max()
        plt.semilogy(circavg(psfmodel.psfDiffraction/maxi, center=(nx//2,nx//2)), label='diffrac.', c='k')
        plt.semilogy(circavg(psf_norm/maxi, center=cxcy), label='data')
        plt.semilogy(circavg(out.psf/maxi, center=cxcy), label='fit')
        plt.axhline(out.flux_bck[1]/out.flux_bck[0], c='C1', ls='--', label='bck fit')
        plt.axvline(papyrus.Nact/2*sampling, c='k', ls=':', label='AO')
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
        plt.ylim(1e-4,2)
        plt.xlim(right=nx//2)
        plt.legend()
        
        plt.subplot(236)
        plt.text(0, 0.1, 'Strehl(max) : %.1f %%\n\nWVL : %s um \n\nStrehl(fit) : %s %%\n\nSeeing : %.1f \"'%(100*sr, wvl*samp_list/sampling*1e6, np.round(1000*sr_psfao)/10, seeing_550), size=20)
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(path_plot, f"{folder_name}_fitted_psf.png"), dpi=200)
        plt.show()
        
        #%%
        
        if save_png:
            plt.savefig(path+r'process\\fitting_'+psf_name[:-5]+'.png')
        
        #% PLOT INSTANTANEOUS
        from matplotlib.patches import Ellipse
        
        cx_raw = np.zeros(cube_c.shape[0])
        cy_raw = np.zeros(cube_c.shape[0])
        maxi = np.zeros(cube_c.shape[0])
        flux = np.zeros(cube_c.shape[0])
        
        for i in range(cube_c.shape[0]):
            cx_raw[i],cy_raw[i] = compute_cog(cube_c[i,...], bkg_c, low=0.4)
            maxi[i] = np.max(cube_c[i,...]-bkg_c)
            flux[i] = np.sum(cube_c[i,...]-bkg_c)
        
        cx_avg = int(round(np.mean(cx_raw)))
        cy_avg = int(round(np.mean(cy_raw)))
        
        sr_instant = cube_c[:,cx_avg,cy_avg] - bkg_c[cx_avg,cy_avg]
        
        cx = cx_raw/sampling
        cy = cy_raw/sampling
        
        cx -= np.mean(cx)
        cy -= np.mean(cy)
        
        maxi = maxi/flux
        maxi /= np.mean(maxi)
        
        var_x = np.var(cx)
        var_y = np.var(cy)
        var_xy = np.sum(cx*cy)/len(cx)
        corr = np.array([[var_x,var_xy],[var_xy,var_y]])
        
        eigval, eigvec = np.linalg.eigh(corr)
        theta = np.arctan2(eigvec[0,1], eigvec[0,0]) * 180/np.pi
        
        maxi_tf = fftshift(fft(fftshift(maxi)))
        f = np.arange(len(maxi)) - len(maxi)//2
        maxi_tf[np.abs(f)>10] = 0
        maxi_filter = np.real(ifftshift(ifft(ifftshift(maxi_tf))))
        maxi_std = np.std(maxi)
        
        plt.figure(2, figsize=(20,5))
        plt.clf()
        
        plt.subplot(131)
        plt.title('CoG    std=(%.1f,%.1f) $\lambda/D$'%(np.sqrt(eigval[1]),np.sqrt(eigval[0])))
        plt.scatter(cx, cy, alpha=0.2)
        plt.gca().add_patch(Ellipse((0,0), 2*np.sqrt(eigval[0]), 2*np.sqrt(eigval[1]), angle=theta, ec='r', fc='none', lw=2))
        plt.xlabel('Position [$\lambda/D$]')
        plt.ylabel('Position [$\lambda/D$]')
        
        plt.subplot(132)
        plt.title('maximum / avg(maximum)')
        plt.plot(maxi, label='data')
        plt.plot(maxi_filter, c='k', label='low pass $\pm$ std')
        plt.plot(maxi_filter+maxi_std, c='k', ls='--')
        plt.plot(maxi_filter-maxi_std, c='k', ls='--')
        plt.xlabel('Frame')
        plt.legend()
        
        plt.subplot(133)
        plt.title('Maximum : cumul PSD')
        f,p = welch(maxi, nperseg=256)
        plt.plot(f,np.cumsum(p*f[1]), label='data')
        plt.plot([f[0],f[-1]],[0, np.var(maxi)], label='white noise', c='k')
        plt.xlabel('Frequency [frame$^{-1}$]')
        plt.legend()
        
        plt.tight_layout()
        
        if save_png:
            plt.savefig(path+r'process\\jitter_'+psf_name[:-5]+'.png')
            
        
        plt.figure(3, figsize=(22,5))
        plt.clf()
        mini = np.argmin(maxi)
        nf = 7
        
        for i in range(nf):
            plt.subplot(1,nf,i+1)
            i_f = mini+i-nf//2
            plt.title('Frame %u'%i_f)
            try:
                plt.imshow(cube_c[i_f,...]-bkg_c, vmin=0, vmax=psf_c.max(), cmap='Spectral_r')
                plt.colorbar(orientation='horizontal')
                plt.axvline(cx_raw[i_f], c='r', ls=':')
                plt.axhline(cy_raw[i_f], c='r', ls=':')
                plt.xlim(nx//4, 3*nx//4)
                plt.ylim(nx//4, 3*nx//4)
            except IndexError:
                pass
            
        plt.tight_layout()
            
        if save_png:
            plt.savefig(path+r'process\\fading_'+psf_name[:-5]+'.png')
            
            
        plt.figure(4, figsize=(22,5))
        plt.clf()
        mini = np.argmin(maxi)
        nf = 7
        
        for i in range(nf):
            plt.subplot(1,nf,i+1)
            i_f = (i*(cube_c.shape[0]-1)) // nf
            plt.title('Frame %u'%i_f)
            plt.imshow(cube_c[i_f,...]-bkg_c, vmin=0, vmax=psf_c.max(), cmap='Spectral_r')
            plt.colorbar(orientation='horizontal')
            plt.axvline(cx_raw[i_f], c='r', ls=':')
            plt.axhline(cy_raw[i_f], c='r', ls=':')
            plt.xlim(nx//4, 3*nx//4)
            plt.ylim(nx//4, 3*nx//4)
            
        plt.tight_layout()
            
        if save_png:
            plt.savefig(path+r'process\\cog_follow_'+psf_name[:-5]+'.png')
            
        #% SAVE DATA
        all_cog_maj += [np.sqrt(eigval[0])]
        all_cog_min += [np.sqrt(eigval[1])]
        all_theta += [theta]
        all_sr += [sr_psfao]#[sr_psfao[0]]
        all_seeing += [seeing_550]
        all_po4ao += ['PO4AO' in psf_name.upper()]
        


#%% PLOT STATS

x_seeing_550 = np.arange(1, 6, 0.1)
x_seeing = x_seeing_550 * (wvl/550e-9)**(-1/5)
r0 = wvl/x_seeing * rad2arcsec
freq_cutoff = papyrus.Nact / (2*papyrus.D)

var_fit = var_fitting(r0, freq_cutoff)

windspeed = 20
nmode = np.pi * (papyrus.Nact/2)**2
nradial = round(np.sqrt(2*nmode))
bandwidth = 1000 / 20
var_temp = var_temporal(papyrus.D, r0, nradial, windspeed, bandwidth)

ncpa_nm = 50
var_ncpa = (2*np.pi*ncpa_nm/(wvl*1e9))**2

sr_marechal = 100 * np.exp(-(var_fit+var_temp+var_ncpa))

plt.close('all')

plt.figure(1, figsize=(20,6))
plt.clf()

plt.subplot(141)
plt.scatter(all_seeing, 100*np.array(all_sr), label='integrator', s=60)
plt.scatter(np.array(all_seeing)[all_po4ao], 100*np.array(all_sr)[all_po4ao], label='PO4AO', s=60)
#plt.plot(x_seeing_550, sr_fit_marechal, c='k', label='fitting')
plt.plot(x_seeing_550, sr_marechal, c='k', ls='--', label='fitting + temporal(%u m/s)'%round(windspeed), zorder=0)
plt.xlabel('Seeing [arcsec] @ 550 nm')
plt.ylabel('Strehl [%%] @ %u nm'%(wvl*1e9))
plt.xlim(2, 5)
plt.yticks(np.arange(0,100,5))
plt.ylim(0, 45)
plt.grid()
plt.legend(loc='upper right')


plt.subplot(142)
plt.scatter(all_cog_maj, all_cog_min, s=60, label='integrator')
plt.scatter(np.array(all_cog_maj)[all_po4ao], np.array(all_cog_min)[all_po4ao], s=60, label='PO4AO')
plt.plot([0,5], [0,5], c='k', alpha=0.2)
plt.xlabel('CoG std minor [lambda/D]')
plt.ylabel('CoG std major [lambda/D]')
plt.xlim(0, 0.7)
plt.ylim(0, 1.2)
plt.grid(which='both')
plt.legend()

plt.subplot(143)
plt.hist(np.array(all_theta)%180, bins=8)
plt.ylabel('counts')
plt.xlabel('CoG major/minor angle [°]')
plt.grid()

plt.subplot(144)
plt.hist(all_cog_maj, bins=np.linspace(0, 2, num=20), label='minor')
plt.hist(all_cog_min, bins=np.linspace(0, 2, num=20), histtype='step', fc='none', ec='C1', lw=3, label='major')
plt.ylabel('counts')
plt.xlabel('CoG std [lambda/D]')
plt.grid()
plt.legend()
plt.xlim(0, 1.2)

plt.tight_layout()
