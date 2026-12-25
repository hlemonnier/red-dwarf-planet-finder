"""Where on the sky does the dip come from? Difference between the pixels just outside and during the transits, compared with
the position of the star and of its catalogue neighbours."""

import io, re, numpy as np, pandas as pd, requests, warnings
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import minimize
from scipy.special import erf

warnings.filterwarnings("ignore")
B = "https://stpubdata.s3.us-east-1.amazonaws.com/"
BAD = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 512 | 2048 | 4096 | 16384


def tpf(key):
    b = requests.get(B + key.replace("_lc.fits", "_tp.fits"), timeout=180).content
    h = fits.open(io.BytesIO(b), memmap=False)
    d = h[1].data
    return (
        np.asarray(d["TIME"], float),
        np.asarray(d["FLUX"], np.float32),
        np.asarray(d["QUALITY"], int),
        np.asarray(h[2].data),
        WCS(h[2].header),
        dict(cam=h[0].header["CAMERA"], ccd=h[0].header["CCD"]),
    )


def blob(sh, x, y, s):
    f = lambda c, n: (
        0.5 * (erf((np.arange(n) + 0.5 - c) / (s * 2**0.5)) - erf((np.arange(n) - 0.5 - c) / (s * 2**0.5)))
    )
    return np.outer(f(y, sh[0]), f(x, sh[1]))


def difference(key, P, ep, D):
    """D in days. returns difference image, its error, mean image, wcs, aperture"""
    t, f, q, ap, w, m = tpf(key)
    ok = np.isfinite(t) & ((q & BAD) == 0) & np.isfinite(f).any((1, 2))
    t, f = t[ok], f[ok]
    ph = (t - ep + P / 2) % P - P / 2
    k = np.round((t - ep) / P).astype(int)
    num = np.zeros(f.shape[1:])
    den = np.zeros(f.shape[1:])
    n = 0
    for c in np.unique(k):
        i = (k == c) & (np.abs(ph) < 0.42 * D)
        o = (k == c) & (np.abs(ph) > 0.75 * D) & (np.abs(ph) < 2.2 * D)
        a = o & (ph < 0)
        b = o & (ph > 0)
        if i.sum() < 0.3 * 0.84 * D * 720 or a.sum() < 5 or b.sum() < 5:
            continue
        x = np.stack([np.ones(o.sum()), ph[o]], 1)
        g = f[o].reshape(o.sum(), -1)
        co = np.linalg.lstsq(x, g, rcond=None)[0]
        r = g - x @ co
        d = (co[0] + co[1] * ph[i].mean() - f[i].reshape(i.sum(), -1).mean(0)).reshape(f.shape[1:])
        v = (r.var(0) * (1 / i.sum() + 1 / o.sum())).reshape(f.shape[1:]) + 1e-6
        num += d / v
        den += 1 / v
        n += 1
    if n == 0:
        return None
    return dict(diff=num / den, err=1 / np.sqrt(den), mean=np.nanmean(f, 0), wcs=w, ap=ap, n=n, **m)


def locate(r, ra, dec, stars):
    """fit one star-shaped source to the difference image, free position, then at the position of each star. stars: ra, dec, Tmag arrays, the target first"""
    d, e, M = r["diff"], r["err"], r["mean"]
    g = np.isfinite(d) & np.isfinite(e) & (e > 0)
    xs, ys = r["wcs"].all_world2pix(stars[:, 0], stars[:, 1], 0)
    sh = d.shape

    def amp(x, y, s, im=d, er=e):
        h = blob(sh, x, y, s)
        H = np.stack([h[g], np.ones(g.sum())], 1) / er[g][:, None]
        c, *_ = np.linalg.lstsq(H, im[g] / er[g], rcond=None)
        z = ((im[g] / er[g] - H @ c) ** 2).sum()
        return z, c[0], 1 / np.sqrt((H[:, 0] ** 2).sum())

    s0 = 0.75
    f = lambda p: amp(p[0], p[1], s0)[0]
    best = min(
        (
            minimize(f, (xs[0] + dx, ys[0] + dy), method="Nelder-Mead")
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        ),
        key=lambda o: o.fun,
    )
    c0, a, ea = amp(*best.x, s0)
    z = [amp(x, y, s0) for x, y in zip(xs, ys)]
    ra1, de1 = r["wcs"].all_pix2world(best.x[0], best.x[1], 0)
    off = np.hypot((ra1 - ra) * np.cos(np.radians(dec)), de1 - dec) * 3600
    # flux of each star in this image, to translate the dip into a depth on that star
    k = (xs > -1) & (xs < sh[1]) & (ys > -1) & (ys < sh[0])
    H = np.stack(
        [blob(sh, x, y, s0) * 10 ** (-0.4 * (T - stars[0, 2])) for x, y, T in zip(xs[k], ys[k], stars[k, 2])]
    ).sum(0)
    c, *_ = np.linalg.lstsq(np.stack([H[g], np.ones(g.sum())], 1), M[g], rcond=None)
    F0 = c[0]
    return dict(
        offset=float(off),
        dx=float((ra1 - ra) * np.cos(np.radians(dec)) * 3600),
        dy=float((de1 - dec) * 3600),
        chi_free=c0,
        chi=[x[0] for x in z],
        amp=[x[1] for x in z],
        snr=a / ea,
        depth=[x[1] / (F0 * 10 ** (-0.4 * (T - stars[0, 2]))) for x, T in zip(z, stars[:, 2])],
        xy=(best.x[0], best.x[1]),
        sx=xs,
        sy=ys,
        npix=int(g.sum()),
    )
