"""AstroClean AI (HMonster'z, Cosmothon 2026, Problem 03): calibrate -> trails -> glow -> denoise -> trust."""
import numpy as np
from scipy import ndimage as ndi
from skimage.transform import hough_line, hough_line_peaks
from skimage.restoration import denoise_wavelet
from skimage.feature import peak_local_max
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

def calibrate(light, dark, flat):                      # C = (L - D) / F_hat
    f = flat - dark
    n = f.shape[0]; c = slice(n//2 - 25, n//2 + 25)
    f = f / f[c, c].mean()
    return (light - dark) / np.clip(f, 0.3, None)

def remove_trail(img):                                 # rho = x cos(t) + y sin(t)
    hp = img - ndi.median_filter(img, 15)
    m = ndi.binary_opening(hp > 0.12, np.ones((2, 2)))
    h, th, d = hough_line(m, np.deg2rad(np.linspace(-90, 90, 361)))
    _, ang, dist = hough_line_peaks(h, th, d, num_peaks=1)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    mask = np.abs(xx*np.cos(ang[0]) + yy*np.sin(ang[0]) - dist[0]) < 4.5
    w = (~mask).astype(float)
    fill = ndi.gaussian_filter(img*w, 5) / np.clip(ndi.gaussian_filter(w, 5), 1e-3, None)
    return np.where(mask, fill, img), mask, float(np.degrees(ang[0]))

def flatten_glow(img):                                 # B(x,y) = sum a_ij x^i y^j
    n = img.shape[0]; y, x = np.mgrid[:n, :n] / n
    A = np.stack([np.ones(n*n), x.ravel(), y.ravel(), (x*y).ravel(), (x**2).ravel(), (y**2).ravel()], 1)
    keep = np.ones(n*n, bool)
    for _ in range(4):                                 # sigma-clip: stars are ignored
        c, *_ = np.linalg.lstsq(A[keep], img.ravel()[keep], rcond=None)
        r = img.ravel() - A @ c
        keep = np.abs(r) < 2.0 * r[keep].std()
    bg = (A @ c).reshape(n, n)
    return img - bg + 0.02, bg

def denoise(img):                                      # wavelet shrinkage + star-protect
    out = denoise_wavelet(np.clip(img, 0, 1), method='BayesShrink', mode='soft', wavelet_levels=3, rescale_sigma=True)
    stars = ndi.binary_dilation(ndi.gaussian_filter(img, 1) - np.median(img) > 0.12, iterations=3)
    return np.where(stars, img, out), stars

def trust_report(before, after, stars):
    pk = lambda a: peak_local_max(ndi.gaussian_filter(a, 1.5) - np.median(a), min_distance=4, threshold_abs=0.15)
    pb, pa = pk(before), pk(after)
    new = sum(1 for p in pa if len(pb) == 0 or np.min(np.hypot(*(pb - p).T)) > 3)
    flux = after[stars].sum() / before[stars].sum()
    return {'star_flux_kept': float(flux), 'new_stars': int(new), 'stars_before': len(pb)}

def astroclean(light, dark, flat):
    c = calibrate(light, dark, flat)
    t, mask, ang = remove_trail(c)
    g, bg = flatten_glow(t)
    d, stars = denoise(g)
    return dict(cal=c, trail=t, mask=mask, angle=ang, glow=g, bg=bg, out=d, stars=stars, trust=trust_report(g, d, stars))
