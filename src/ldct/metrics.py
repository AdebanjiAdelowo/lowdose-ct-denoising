"""Image-quality metrics in HU: windowed RMSE/PSNR/SSIM, NPS, TTF and a channelized Hotelling observer."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import eval_laguerre

WINDOW = (-160.0, 240.0)  # abdominal soft-tissue window, W400 / L40


def _win(x, window=WINDOW):
    return np.clip(x, *window)


def rmse(x: np.ndarray, ref: np.ndarray, mask: np.ndarray, window=WINDOW) -> float:
    """RMSE (HU) over ``mask`` after clipping both images to the display window."""
    d = _win(x, window) - _win(ref, window)
    return float(np.sqrt((d[mask] ** 2).mean()))


def psnr(x, ref, mask, window=WINDOW) -> float:
    return float(20 * math.log10((window[1] - window[0]) / rmse(x, ref, mask, window)))


def _gauss_filter(a: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, sigma, truncate=3.5, mode="reflect")


def ssim(x, ref, mask, window=WINDOW) -> float:
    """SSIM (Wang et al. 2004; Gaussian window sigma 1.5) on windowed images, averaged over ``mask``."""
    L = window[1] - window[0]
    a, b = _win(x, window), _win(ref, window)
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    ma, mb = _gauss_filter(a), _gauss_filter(b)
    va = _gauss_filter(a * a) - ma**2
    vb = _gauss_filter(b * b) - mb**2
    cab = _gauss_filter(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(s[mask].mean())


# --------------------------------------------------------------------------- #
# Noise power spectrum
# --------------------------------------------------------------------------- #

def nps_2d(noise_rois: np.ndarray, dx: float) -> np.ndarray:
    """2D NPS (HU^2 mm^2) from zero-mean noise ROIs [N, L, L]; each ROI is detrended by its mean.

    NPS(f) = dx^2 / L^2 * <|DFT(roi - mean)|^2>. Its integral over frequency equals the pixel variance.
    """
    r = noise_rois - noise_rois.mean(axis=(1, 2), keepdims=True)
    L = r.shape[-1]
    F = np.fft.fftshift(np.fft.fft2(r), axes=(1, 2))
    return (np.abs(F) ** 2).mean(0) * dx * dx / (L * L)


def radial_profile(img2d: np.ndarray, dx: float, n_bins: int | None = None):
    """Radially averaged profile of a centred 2D spectrum; returns (freq [1/mm], values)."""
    L = img2d.shape[0]
    f = np.fft.fftshift(np.fft.fftfreq(L, d=dx))
    FX, FY = np.meshgrid(f, f)
    fr = np.hypot(FX, FY)
    df = 1.0 / (L * dx)
    nb = n_bins or L // 2
    idx = np.floor(fr / df + 0.5).astype(int)
    sel = idx < nb
    sums = np.bincount(idx[sel], img2d[sel], minlength=nb)
    cnt = np.bincount(idx[sel], minlength=nb)
    return np.arange(nb) * df, sums / np.maximum(cnt, 1)


def nps_summary(noise_rois: np.ndarray, dx: float) -> dict:
    nps = nps_2d(noise_rois, dx)
    f, p = radial_profile(nps, dx)
    var = nps.sum() / (noise_rois.shape[-1] * dx) ** 2
    return dict(noise_sd=float(math.sqrt(var)),
                f_mean=float((f * p).sum() / p.sum()),
                f_peak=float(f[np.argmax(p)]),
                freq=f, nps=p)


# --------------------------------------------------------------------------- #
# Task transfer function from a circular rod (Richard et al. 2012 style)
# --------------------------------------------------------------------------- #

def ttf_from_rod(diff_img: np.ndarray, dx: float, cx: float, cy: float, r_max: float, bin_mm: float = 0.1):
    """TTF from a (noise-averaged) image of a rod on a zero background.

    ``diff_img`` is the mean reconstruction with the rod minus the mean without
    it, so background structure cancels. The radial edge-spread function is
    binned at ``bin_mm``, differentiated to the line-spread function, windowed
    and Fourier transformed. Returns (freq [1/mm], TTF normalised to 1 at f=0,
    f50 [1/mm]).
    """
    n = diff_img.shape[0]
    c = (np.arange(n) - (n - 1) / 2) * dx
    Y, X = np.meshgrid(c, c, indexing="ij")
    rr = np.hypot(X - cx, Y - cy)
    sel = rr < r_max
    nb = int(r_max / bin_mm)
    idx = np.minimum((rr[sel] / bin_mm).astype(int), nb - 1)
    esf = np.bincount(idx, diff_img[sel], minlength=nb) / np.maximum(np.bincount(idx, minlength=nb), 1)
    # empty bins near r=0 are filled by interpolation
    cnt = np.bincount(idx, minlength=nb)
    good = cnt > 0
    rc = (np.arange(nb) + 0.5) * bin_mm
    esf = np.interp(rc, rc[good], esf[good])
    lsf = -np.gradient(esf, bin_mm)
    lsf *= np.hanning(nb)
    T = np.abs(np.fft.rfft(lsf, n=16 * nb))
    f = np.fft.rfftfreq(16 * nb, d=bin_mm)
    T = T / T[0]
    below = np.nonzero(T < 0.5)[0]
    f50 = float(np.interp(0.5, [T[below[0]], T[below[0] - 1]], [f[below[0]], f[below[0] - 1]])) if len(below) else float("nan")
    return f, T, f50


# --------------------------------------------------------------------------- #
# Channelized Hotelling observer with Laguerre-Gauss channels
# --------------------------------------------------------------------------- #

def lg_channels(L: int, dx: float, a_mm: float, n_ch: int = 10) -> np.ndarray:
    """Laguerre-Gauss channels [n_ch, L*L] centred on the ROI (Barrett & Myers)."""
    c = (np.arange(L) - (L - 1) / 2) * dx
    Y, X = np.meshgrid(c, c, indexing="ij")
    r2 = X**2 + Y**2
    out = []
    for j in range(n_ch):
        u = (math.sqrt(2) / a_mm) * np.exp(-math.pi * r2 / a_mm**2) * eval_laguerre(j, 2 * math.pi * r2 / a_mm**2)
        out.append(u.ravel())
    return np.array(out)


def cho_dprime(sp: np.ndarray, sa: np.ndarray, channels: np.ndarray, train_frac: float = 0.5,
               rng: np.random.Generator | None = None, *, paired: bool = False) -> float:
    """Hold-out CHO detectability d' for signal-present / signal-absent ROI sets [N, L, L].

    Template trained on a random ``train_frac`` of each class, d' evaluated on the rest:
    d' = (mean t_sp - mean t_sa) / sqrt((var t_sp + var t_sa) / 2).

    With paired backgrounds, use a shared split so a background cannot
    appear in both template fitting and evaluation.
    """
    rng = rng or np.random.default_rng(0)
    vp = sp.reshape(len(sp), -1) @ channels.T
    va = sa.reshape(len(sa), -1) @ channels.T
    if paired and len(vp) != len(va):
        raise ValueError("paired ROI sets must have the same size")
    ip = rng.permutation(len(vp))
    ia = ip if paired else rng.permutation(len(va))
    kp, ka = int(len(vp) * train_frac), int(len(va) * train_frac)
    tp, ta, ep, ea = vp[ip[:kp]], va[ia[:ka]], vp[ip[kp:]], va[ia[ka:]]
    S = 0.5 * (np.cov(tp, rowvar=False) + np.cov(ta, rowvar=False))
    wt = np.linalg.solve(S, tp.mean(0) - ta.mean(0))
    sp_t, sa_t = ep @ wt, ea @ wt
    return float((sp_t.mean() - sa_t.mean()) / math.sqrt(0.5 * (sp_t.var(ddof=1) + sa_t.var(ddof=1))))
