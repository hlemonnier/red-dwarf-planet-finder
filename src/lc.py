"""Read one TESS 2-minute light curve and reduce it to a 10-minute grid with several channels."""

import io, numpy as np, warnings
from astropy.io import fits

warnings.filterwarnings("ignore")
BIN = 5  # five 2-minute cadences = 10 minutes
NB = 4200  # bins kept per sector (29.2 days)
CH = ["flux", "fmin", "fmax", "bkg", "cx", "cy", "jit", "frac"]
BAD = (
    1 | 2 | 4 | 8 | 16 | 32 | 128 | 512 | 2048 | 4096 | 16384
)  # attitude, safe mode, coarse/Earth point, Argabrightening, desat, manual, impulsive, straylight, scattered light, bad calibration


def robust(x):
    m = np.nanmedian(x)
    return m, 1.4826 * np.nanmedian(np.abs(x - m))


def read(b):
    with fits.open(io.BytesIO(b), memmap=False) as h:
        d = h[1].data
        hd = h[1].header
        t = np.asarray(d["TIME"], float)
        c = np.asarray(d["CADENCENO"], int)
        q = np.asarray(d["QUALITY"], int)
        g = lambda n: np.asarray(d[n], np.float64)
        f = g("PDCSAP_FLUX")
        bk = g("SAP_BKG")
        cx = g("MOM_CENTR1") - g("POS_CORR1")
        cy = g("MOM_CENTR2") - g("POS_CORR2")
        p1, p2 = g("POS_CORR1"), g("POS_CORR2")
        meta = dict(
            crowd=hd.get("CROWDSAP"),
            flfrc=hd.get("FLFRCSAP"),
            cam=h[0].header["CAMERA"],
            ccd=h[0].header["CCD"],
        )
    ok = np.isfinite(t) & np.isfinite(f) & ((q & BAD) == 0)
    return t, c, ok, f, bk, cx, cy, p1, p2, meta


def grid(b, mult=None):
    """mult: optional 2-minute transit model sampled on TIME (used by the injection tests)."""
    t, c, ok, f, bk, cx, cy, p1, p2, meta = read(b)
    if ok.sum() < 3000:
        return None
    med = np.median(f[ok])
    if not med > 0:
        return None
    if mult is not None:
        f = f * mult(t)
    f = f / med - 1
    i = c // BIN
    i0 = i[ok][0]
    i = i - i0
    ok &= (i >= 0) & (i < NB)
    k = i[ok]
    n = np.bincount(k, minlength=NB)

    def mean(x):
        x = np.where(np.isfinite(x), x, np.nan)[ok]
        g = np.isfinite(x)
        nn = np.bincount(k[g], minlength=NB)
        s = np.bincount(k[g], x[g], minlength=NB)
        with np.errstate(all="ignore"):
            return np.where(nn > 0, s / nn, np.nan)

    out = np.full((8, NB), np.nan, np.float32)
    out[0] = mean(f)
    lo = np.full(NB, np.inf)
    hi = np.full(NB, -np.inf)
    np.minimum.at(lo, k, f[ok])
    np.maximum.at(hi, k, f[ok])
    out[1] = np.where(n > 0, lo, np.nan)
    out[2] = np.where(n > 0, hi, np.nan)
    out[3] = mean(bk)
    out[4] = mean(cx)
    out[5] = mean(cy)
    out[6] = mean(np.hypot(p1 - np.nanmedian(p1), p2 - np.nanmedian(p2)))
    out[7] = n / BIN
    tm = mean(t)
    g = np.isfinite(tm)
    idx = np.arange(NB)
    cf = np.polyfit(idx[g], tm[g], 3)
    t0 = np.polyval(cf, idx)  # smooth time grid (barycentric drift < 0.1 s off a cubic)
    meta.update(med=float(med), t0=float(t0[0]), cf=cf.tolist(), n=int(ok.sum()))
    return out, meta


def split(g):
    """The 8 channels of grid() as the network wants them: brightness as it is, the five others centred and compressed."""
    x = g[3:].copy()
    for c in range(4):
        md = np.nanmedian(x[c])
        s = 1.4826 * np.nanmedian(np.abs(x[c] - md))
        x[c] = np.arcsinh((x[c] - md) / (s if s > 0 else 1))
    return g[:3], x
