"""Fast version of lc.py: one TESS 2-minute light curve file to the 10-minute grid. Same numbers, about ten times cheaper."""

import numpy as np, numba as nb

NB = 4200
BIN = 5
BAD = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 512 | 2048 | 4096 | 16384
SIZE = {"D": (">f8", 8), "E": (">f4", 4), "J": (">i4", 4)}
WANT = [
    "TIME",
    "CADENCENO",
    "SAP_BKG",
    "PDCSAP_FLUX",
    "QUALITY",
    "MOM_CENTR1",
    "MOM_CENTR2",
    "POS_CORR1",
    "POS_CORR2",
]


def header(b, o):
    h = {}
    while True:
        for i in range(o, o + 2880, 80):
            c = b[i : i + 80]
            k = c[:8].strip().decode()
            if k == "END":
                return h, o + 2880
            if c[8:10] == b"= ":
                h[k] = c[10:].split(b"/")[0].strip().strip(b"'").strip().decode()
        o += 2880


def table(b):
    p, o = header(b, 0)
    h, o = header(b, o)
    n, w = int(h["NAXIS2"]), int(h["NAXIS1"])
    dt, at = [], 0
    for i in range(1, int(h["TFIELDS"]) + 1):
        t, s = SIZE[h[f"TFORM{i}"].lstrip("1")]
        dt.append((h[f"TTYPE{i}"], t))
        at += s
    assert at == w
    d = np.frombuffer(b, dtype=np.dtype(dt), count=n, offset=o)
    return p, h, d


@nb.njit(cache=True, nogil=True)
def bins(t, c, q, f, x, med, i0, NB, BIN):
    """means over the 10-minute bins. x: (5,n) background, two centroids, pointing"""
    m = x.shape[0]
    s = np.zeros((m + 2, NB))
    k = np.zeros((m + 2, NB), np.int32)
    lo = np.full(NB, np.inf)
    hi = np.full(NB, -np.inf)
    for i in range(len(t)):
        if not (np.isfinite(t[i]) and np.isfinite(f[i]) and (q[i] & BAD) == 0):
            continue
        j = c[i] // BIN - i0
        if j < 0 or j >= NB:
            continue
        y = f[i] / med - 1
        s[0, j] += y
        k[0, j] += 1
        lo[j] = min(lo[j], y)
        hi[j] = max(hi[j], y)
        s[1, j] += t[i]
        k[1, j] += 1
        for r in range(m):
            v = x[r, i]
            if np.isfinite(v):
                s[r + 2, j] += v
                k[r + 2, j] += 1
    for r in range(m + 2):
        for j in range(NB):
            s[r, j] = s[r, j] / k[r, j] if k[r, j] > 0 else np.nan
    for j in range(NB):
        if k[0, j] == 0:
            lo[j] = hi[j] = np.nan
    return s, k[0], lo, hi


def num(h, k):
    try:
        return float(h[k])
    except (KeyError, ValueError):
        return np.nan


def grid(b, seg=0):
    """seg 1: the second 29.2 days of a file, for sectors 97 and 98, which last up to 58 days"""
    p, h, d = table(b)
    g = lambda n: d[n].astype(np.float64)
    t, f = g("TIME"), g("PDCSAP_FLUX")
    c, q = d["CADENCENO"].astype(np.int64), d["QUALITY"].astype(np.int64)
    ok = np.isfinite(t) & np.isfinite(f) & ((q & BAD) == 0)
    n = int(ok.sum())
    if n < 3000:
        return None
    med = np.median(f[ok])
    if not med > 0:
        return None
    p1, p2 = g("POS_CORR1"), g("POS_CORR2")
    x = np.stack(
        [
            g("SAP_BKG"),
            g("MOM_CENTR1") - p1,
            g("MOM_CENTR2") - p2,
            np.hypot(p1 - np.nanmedian(p1), p2 - np.nanmedian(p2)),
        ]
    )
    i0 = int(c[ok][0] // BIN) + seg * NB
    if seg and int(((c[ok] // BIN >= i0) & (c[ok] // BIN < i0 + NB)).sum()) < 3000:
        return None
    s, k, lo, hi = bins(t, c, q, f, x, med, i0, NB, BIN)
    out = np.stack([s[0], lo, hi, s[2], s[3], s[4], s[5], k / BIN]).astype(np.float32)
    g_ = np.isfinite(s[1])
    idx = np.arange(NB)
    cf = np.polyfit(idx[g_], s[1][g_], 3)
    m = dict(
        crowd=num(h, "CROWDSAP"),
        flfrc=num(h, "FLFRCSAP"),
        cam=int(p["CAMERA"]),
        ccd=int(p["CCD"]),
        med=float(med),
        t0=float(cf[3]),
        n=n,
        c1=cf[2],
        c2=cf[1],
        c3=cf[0],
    )
    return out, m


@nb.njit(cache=True, nogil=True)
def _comp(x, y):
    """centred on the median, divided by the scatter, compressed; writes to y"""
    for c in range(x.shape[0]):
        v = x[c][np.isfinite(x[c])]
        if len(v) == 0:
            continue
        md = np.median(v)
        s = 1.4826 * np.median(np.abs(v - md))
        if not s > 0:
            s = 1.0
        for j in range(x.shape[1]):
            y[c, j] = np.arcsinh((x[c, j] - md) / s)


def split(g):
    x = g[3:].copy()
    _comp(g[3:7].astype(np.float64), x)
    return g[:3], x
