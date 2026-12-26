"""Light curves of the sectors that the search never read: NASA and MIT full-frame light curves, then image cut-outs.

star_data gives, for each sector, the depth of a box of the length of the transit at every moment, and its error."""

import contextlib, io, time, warnings, zipfile
import concurrent.futures as cf, numpy as np, pandas as pd, numba as nb, requests
from astropy.io import fits
from astropy.wcs import WCS

warnings.filterwarnings("ignore")

BUCKET = "https://stpubdata.s3.us-east-1.amazonaws.com/"


DT = 10 / 1440.0  # step of the 10-minute grid, days


BAD = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 512 | 2048 | 4096 | 16384  # same quality bits as the search


def read(b):
    """b: bytes of a 2-minute light curve file"""
    with fits.open(io.BytesIO(b), memmap=False) as h:
        d, hd, h0 = h[1].data, h[1].header, h[0].header
        g = lambda n: np.asarray(d[n], np.float64)
        r = dict(
            t=g("TIME"),
            q=np.asarray(d["QUALITY"], int),
            f=g("PDCSAP_FLUX"),
            sap=g("SAP_FLUX"),
            bkg=g("SAP_BKG"),
            p1=g("POS_CORR1"),
            p2=g("POS_CORR2"),
            cx=g("MOM_CENTR1"),
            cy=g("MOM_CENTR2"),
            cam=int(h0["CAMERA"]),
            ccd=int(h0["CCD"]),
            sector=int(h0["SECTOR"]),
            crowd=hd.get("CROWDSAP") or np.nan,
            flfrc=hd.get("FLFRCSAP") or np.nan,
            tmag=h0.get("TESSMAG") or np.nan,
        )
    r["cx"] = r["cx"] - r["p1"]
    r["cy"] = r["cy"] - r["p2"]
    r["ok"] = np.isfinite(r["t"]) & np.isfinite(r["f"]) & ((r["q"] & BAD) == 0)
    if r["ok"].sum() < 3000 or not np.median(r["f"][r["ok"]]) > 0:
        return None
    r["med"] = float(np.median(r["f"][r["ok"]]))
    r["f"] = r["f"] / r["med"]
    r["sapmed"] = float(np.nanmedian(r["sap"][r["ok"]]))
    r["sap"] = r["sap"] / r["sapmed"]
    r["bkg"] = r["bkg"] / r["med"]  # background light in the aperture, in units of the star
    return r


def noise(x):
    d = x[2:] - 2 * x[1:-1] + x[:-2]
    return max(1.4826 * np.nanmedian(np.abs(d)) / np.sqrt(6), 1e-7)


def tenmin(r, ch):
    """averages on a regular 10-minute grid. returns grid times, count, dict of channels"""
    t = r["t"]
    ok = r["ok"]
    t0 = t[ok][0]
    n = int((t[ok][-1] - t0) / DT) + 1
    i = np.floor((t[ok] - t0) / DT).astype(int)
    c = np.bincount(i, minlength=n)
    o = {}
    for k in ch:
        x = r[k][ok]
        g = np.isfinite(x)
        m = np.bincount(i[g], minlength=n)
        with np.errstate(all="ignore"):
            o[k] = np.where(m > 0, np.bincount(i[g], x[g], minlength=n) / m, np.nan)
    return t0 + (np.arange(n) + 0.5) * DT, c, o


def rotation(t, y):
    """strongest period of the star between 0.1 and 13 d and the share of the variance in it"""
    g = np.isfinite(y)
    lo, hi = np.nanpercentile(y, [1, 97])
    z = np.where(g, np.clip(y, lo, hi), 0.0)
    z[g] -= z[g].mean()
    n = 1 << 15
    p = np.abs(np.fft.rfft(z, n)) ** 2
    fr = np.fft.rfftfreq(n, DT)
    k = (fr > 1 / 13) & (fr < 10)
    i = int(np.argmax(p * k))
    return 1 / fr[i], 2 * p[i] / g.sum() / max((z[g] ** 2).sum(), 1e-20)


@nb.njit(cache=True)
def _solve(G, h):
    """Cholesky solution of G x = h; returns x and the last diagonal element of the inverse"""
    n = len(h)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = G[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 1e-12 * G[i, i] or s <= 0:
                    return np.full(n, np.nan), np.nan
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    y = np.zeros(n)
    for i in range(n):
        s = h[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return x, 1 / L[n - 1, n - 1] ** 2


@nb.njit(cache=True)
def boxscan(Y, ok, W, H, C, S, step=1, i0=0, k0=0):
    """Local least squares at every bin i: channel = polynomial of order 3 (+ sine and cosine of the rotation when C, S are given) + box of width W bins.
    Y (nch, n). Returns the box coefficient of every channel (nch, n) and the formal factor sqrt of its variance (n).
    Only every step-th bin is computed, and all bins within k0 of i0."""
    nc, n = Y.shape
    nr = C.shape[0]
    m = 5 + 2 * nr
    out = np.full((nc, n), np.nan)
    fac = np.full(n, np.nan)
    v = np.zeros(m)
    l = W // 2
    for i in range(n):
        if i % step and abs(i - i0) > k0:
            continue
        G = np.zeros((m, m))
        h = np.zeros((nc, m))
        nin = 0
        nl = 0
        nr_ = 0
        for j in range(max(0, i - H), min(n, i + H + 1)):
            if not ok[j]:
                continue
            x = (j - i) / H
            inn = -l <= j - i < W - l
            v[0] = 1
            v[1] = x
            v[2] = x * x
            v[3] = x * x * x
            for k in range(nr):
                v[4 + 2 * k] = C[k, j]
                v[5 + 2 * k] = S[k, j]
            v[m - 1] = 1.0 if inn else 0.0
            nin += inn
            if j - i < -l and j - i >= -l - W:
                nl += 1
            if j - i >= W - l and j - i < 2 * W - l:
                nr_ += 1
            for a in range(m):
                for b in range(a + 1):
                    G[a, b] += v[a] * v[b]
                for c in range(nc):
                    h[c, a] += v[a] * Y[c, j]
        if nin < 0.5 * W or nl + nr_ < 0.5 * W:
            continue
        for a in range(m):
            for b in range(a):
                G[b, a] = G[a, b]
        for c in range(nc):
            x_, q = _solve(G, h[c])
            out[c, i] = x_[m - 1]
        fac[i] = np.sqrt(q)
    return out, fac


def fetch(url, tries=5, timeout=120):
    for a in range(tries):
        try:
            r = requests.get(url if url.startswith("http") else BUCKET + url, timeout=timeout)
            if r.status_code in (403, 404):
                return None
            r.raise_for_status()
            return r.content
        except Exception:
            time.sleep(0.6 * 2**a)
    return None


def boxseries(T, y, ok, D, per=()):
    """depth of a box of length D centred on every bin, with its error (white noise x excess scatter of the light curve)"""
    n = len(T)
    W = max(3, int(round(D / DT)))
    H = int(np.clip(3 * D, 0.42, 1.5) / DT)
    C = np.array([np.cos(2 * np.pi * T / p) for p in per]).reshape(len(per), n)
    S = np.array([np.sin(2 * np.pi * T / p) for p in per]).reshape(len(per), n)
    z = np.where(ok, y, np.nan)
    med = (
        pd.Series(z)
        .rolling(31, center=True, min_periods=6)
        .median()
        .interpolate(limit_direction="both")
        .values
    )
    s = noise(z[np.isfinite(z)])
    ok = ok & ~(np.nan_to_num(z - med) > 5 * s)
    co, fac = boxscan(np.nan_to_num(y)[None], ok, W, H, C, S)
    e = s * fac
    q = -co[0] / e
    g = np.isfinite(q)
    red = max(1.0, 1.4826 * np.median(np.abs(q[g] - np.median(q[g])))) if g.sum() > 100 else np.nan
    return -co[0], e * red


def sector_series(r, D):
    """2-minute light curve -> times, depth, error of the box statistic"""
    T, c, g = tenmin(r, ("f",))
    ok = (c >= 2) & np.isfinite(g["f"])
    p, pw = rotation(T, np.where(ok, g["f"] - 1, np.nan))
    d, e = boxseries(T, g["f"], ok, D, (p, p / 2) if pw > 0.25 and 0.12 < p < 2.5 else ())
    return T, d, e


def qlp_url(tic, s):
    i = f"{tic:016d}"
    return f"{BUCKET}mast/hlsp/qlp/s{s:04d}/{i[:4]}/{i[4:8]}/{i[8:12]}/{i[12:]}/hlsp_qlp_tess_ffi_s{s:04d}-{i}_tess_v01_llc.fits"


def spoc_url(tic, s):
    i = f"{tic:016d}"
    return f"{BUCKET}mast/hlsp/tess-spoc/s{s:04d}/target/{i[:4]}/{i[4:8]}/{i[8:12]}/{i[12:]}/hlsp_tess-spoc_tess_phot_{i}-s{s:04d}_tess_v1_lc.fits"


def read_ffi(b, kind):
    """time, flux and good images of a published full-frame light curve (QLP or TESS-SPOC)"""
    with fits.open(io.BytesIO(b), memmap=False) as h:
        d = h[1].data
        t = np.asarray(d["TIME"], float)
        q = np.asarray(d["QUALITY"], int)
        if kind == "qlp":
            return t, np.asarray(d["SAP_FLUX"], float), q == 0
        return t, np.asarray(d["PDCSAP_FLUX"], float), (q & BAD) == 0


def box_ffi(t, f, q, D):
    """time, flux, good -> 10 or 30 minute grid, depth and error of a box of length D at every step"""
    k = q & np.isfinite(t) & np.isfinite(f) & (f > 0)
    if k.sum() < 200:
        return None
    t, f = t[k], f[k] / np.median(f[k])
    dt = float(np.median(np.diff(t)))
    st = max(DT, dt)  # step of this grid: 10 or 30 minutes
    n = int((t[-1] - t[0]) / st) + 1
    i = np.minimum(np.floor((t - t[0]) / st + 0.25).astype(int), n - 1)
    c = np.bincount(i, minlength=n)
    with np.errstate(all="ignore"):
        y = np.bincount(i, f, minlength=n) / c
    T = t[0] + np.arange(n) * st
    ok = c > 0
    W = max(2, int(round(D / st)))
    H = int(np.clip(3 * D, 0.42, 1.5) / st)
    s = noise(y[ok])
    med = (
        pd.Series(np.where(ok, y, np.nan))
        .rolling(max(5, int(0.21 / st)), center=True, min_periods=3)
        .median()
        .interpolate(limit_direction="both")
        .values
    )
    ok &= ~(np.nan_to_num(y - med) > 5 * s)
    co, fac = boxscan(np.nan_to_num(y)[None], ok, W, H, np.zeros((0, n)), np.zeros((0, n)))
    e = s * fac
    q = -co[0] / e
    g = np.isfinite(q)
    if g.sum() < 50:
        return None
    red = max(1.0, 1.4826 * np.median(np.abs(q[g] - np.median(q[g]))))
    return T, -co[0], e * red


CUT = "https://mast.stsci.edu/tesscut/api/v0.1/"


def cut_light(ra, dec, sector, half=1, size=13):
    """light curve made here from the full-frame images themselves (TESScut), for the sectors where nobody publishes one: 3 x 3 pixels around the star
    minus the sky (per image, median of the faintest 40% of the pixels). Not corrected for the light of the neighbours. About 3 s."""
    r = requests.get(
        CUT + "astrocut",
        params=dict(ra=round(ra, 5), dec=round(dec, 5), y=size, x=size, units="px", sector=sector),
        timeout=400,
    )
    if not r.ok or r.content[:2] != b"PK":
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    out = None
    for name in z.namelist():
        with fits.open(io.BytesIO(z.read(name)), memmap=False) as h:
            d = h[1].data
            t, F, q = (
                np.asarray(d["TIME"], float),
                np.asarray(d["FLUX"], float),
                np.asarray(d["QUALITY"], int),
            )
            w = WCS(h[2].header)
        x, y = [int(np.round(float(v))) for v in w.all_world2pix([[ra, dec]], 0)[0]]
        if not (half <= x < size - half and half <= y < size - half):
            continue
        ok = np.isfinite(t) & (t > 0) & ((q & BAD) == 0) & np.isfinite(F).all((1, 2))
        if ok.sum() < 200:
            continue
        m = np.median(F[ok], 0)
        sky = np.median(F[:, m <= np.quantile(m, 0.4)], 1)
        f = F[:, y - half : y + half + 1, x - half : x + half + 1].sum((1, 2)) - (2 * half + 1) ** 2 * sky
        # images drowned in scattered light are not used
        ok &= np.abs(sky - np.median(sky[ok])) < 10 * f[ok].clip(1).mean() / (2 * half + 1) ** 2
        if (ok & (f > 0)).sum() >= 200:  # empty cut-outs near the edge of a detector hold no light
            out = t, f, ok
    return out


def cut_sectors(ra, dec):
    """sectors that observed this position"""
    r = requests.get(CUT + "sector", params=dict(ra=float(ra), dec=float(dec)), timeout=60)
    r.raise_for_status()
    return sorted({int(x["sector"]) for x in r.json().get("results", [])})


def light(tic, keys, pos, last=109):
    """every light curve of a star: 2-minute files (keys: list of sector, address), then full-frame light curves and cut-outs of the other
    sectors. Yields (sector, kind, content): content is what read() gives for "2min", else time, flux and good images"""
    seen = set()
    with cf.ThreadPoolExecutor(12) as ex:
        for (s, k), b in zip(keys, ex.map(lambda x: fetch(x[1]), keys)):
            r = read(b) if b else None
            if r is not None:
                seen.add(s)
                yield s, "2min", r

        def one(s):
            b = fetch(qlp_url(tic, s))
            if b is not None:
                return b, "qlp"
            return fetch(spoc_url(tic, s)) if s <= 86 else None, "spoc"

        L = [s for s in range(1, last + 1) if s not in seen]
        for s, (b, kind) in zip(L, ex.map(one, L)):
            r = None
            if b is not None:
                with contextlib.suppress(Exception):  # a few published files are broken
                    r = read_ffi(b, kind)
            if r and (r[2] & np.isfinite(r[0]) & (r[1] > 0)).sum() >= 200:
                seen.add(s)
                yield s, kind, r
    L = []
    with contextlib.suppress(Exception):  # the server is often busy: only the published light curves then
        L = [q for q in cut_sectors(*pos) if q not in seen]
    for q in L:
        r = None
        with contextlib.suppress(Exception):
            r = cut_light(*pos, q)
        if r:
            yield q, "cutout", r


def star_data(tic, keys, D, pos):
    """(sector, kind, time, depth, error) of a box of length D (days) at every step, for all light curves of the star"""
    out = []
    for s, kind, r in light(tic, keys, pos):
        b = sector_series(r, D) if kind == "2min" else box_ffi(*r, D)
        if b is not None:
            out.append((s, kind, *b))
    return sorted(out, key=lambda x: x[0])
