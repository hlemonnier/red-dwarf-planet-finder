"""Pixels of one sector -> for every 10-minute step, the evidence that each catalogued star dims for a time D around it.
Local straight baseline on both sides, NASA's pixel response, noise covariance between pixels measured on the sector itself."""

import os, sys

os.environ["OMP_NUM_THREADS"] = "1"
import paths
import io, os, json, numpy as np, pandas as pd, requests, warnings, pickle, time

warnings.filterwarnings("ignore")
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import minimize
import PRF, fold, glob, traceback, concurrent.futures as cf

B = "https://stpubdata.s3.us-east-1.amazonaws.com/"
BAD = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 512 | 2048 | 4096 | 16384
DT = 10 / 1440.0
HERE = paths.WORK


def web(u):
    for i in range(6):
        try:
            r = requests.get(u, timeout=240)
            if r.status_code == 200:
                return r.content
        except Exception:
            pass
        time.sleep(3 * (i + 1))
    raise IOError(u)


def prf(cam, ccd, sector, col, row):
    root = f"{HERE}prf/{'a' if sector < 4 else 'b'}/"
    d = f"{root}cam{cam}_ccd{ccd}/"
    if not os.path.exists(d + "done"):
        os.makedirs(d, exist_ok=True)
        u = f"https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s000{1 if sector < 4 else 4}/cam{cam}_ccd{ccd}/"
        import re

        for f in sorted(set(re.findall(r'href="([^"]+\.fits)"', web(u).decode()))):
            f = f.split("/")[-1]
            if "phot" in f:
                continue
            b = web(u + f)
            open(d + f + f".{os.getpid()}", "wb").write(b)
            os.rename(d + f + f".{os.getpid()}", d + f)
        open(d + "done", "w").write("1")
    return PRF.TESS_PRF(
        cam, ccd, sector, float(np.clip(col, 50, 2080)), float(np.clip(row, 10, 2030)), localdatadir=root
    )


def gaia(tic, year, rad=150):
    d = pd.DataFrame(json.load(open(f"{HERE}gaia/{tic}.json")))
    s = pd.read_parquet(paths.SIGNALS).drop_duplicates("tic").set_index("tic").loc[tic]
    x = (d.phot_bp_mean_mag - d.phot_rp_mean_mag).astype(float)
    G = d.phot_g_mean_mag.astype(float)
    d["T"] = np.where(
        np.isfinite(x), G - 0.00522555 * x**3 + 0.0891337 * x**2 - 0.633923 * x + 0.0324473, G - 0.43
    )
    pr = d.pmra.astype(float).fillna(0) / 3.6e6
    pd_ = d.pmdec.astype(float).fillna(0) / 3.6e6
    c = np.cos(np.radians(d.dec))
    d["ra1"] = d.ra + pr * (year - 2016) / c
    d["de1"] = d.dec + pd_ * (year - 2016)
    # the target: brightest star within 3 arcsec of the catalogue position at epoch 2000-2016
    ok = (np.hypot((d.ra + pr * (-16) / c - s.RA_OBJ) * c, d.dec + pd_ * (-16) - s.DEC_OBJ) * 3600 < 4) | (
        np.hypot((d.ra - s.RA_OBJ) * c, d.dec - s.DEC_OBJ) * 3600 < 4
    )
    i = (d["T"].where(ok)).idxmin()
    d["sep"] = np.hypot((d.ra1 - d.ra1[i]) * c, d.de1 - d.de1[i]) * 3600
    d = d[d.sep < rad + 100].copy()
    d["target"] = d.index == i
    return d.sort_values(["target", "sep"], ascending=[False, True]).reset_index(drop=True)


def load(b, cut):
    h = fits.open(io.BytesIO(b), memmap=False)
    d = h[1].data
    hd = h[1].header
    if cut:
        k = 5
        ap = None
    else:
        k = [i for i in range(1, 30) if hd.get(f"TTYPE{i}") == "FLUX"][0]
        ap = h[2].data
    t = np.asarray(d["TIME"], float)
    f = np.asarray(d["FLUX"], np.float32)
    q = np.asarray(d["QUALITY"], int)
    ok = np.isfinite(t) & ((q & BAD) == 0) & np.isfinite(f).any((1, 2)) & (np.nansum(np.abs(f), (1, 2)) > 0)
    return dict(
        t=t[ok],
        f=f[ok],
        q=q,
        tall=t,
        ap=ap,
        wcs=WCS(h[2].header),
        col=hd[f"1CRV{k}P"],
        row=hd[f"2CRV{k}P"],
        cam=h[0].header["CAMERA"],
        ccd=h[0].header["CCD"],
        sector=h[0].header["SECTOR"],
    )


def bin10(t, f):
    dt = np.median(np.diff(t))
    if dt > 5 / 1440.0:
        return t, f, dt
    i = np.floor((t - t[0]) / DT).astype(int)
    u, j, n = np.unique(i, return_inverse=True, return_counts=True)
    T = np.bincount(j, t) / n
    g = np.nan_to_num(f.reshape(len(t), -1))
    F = np.zeros((len(u), g.shape[1]))
    np.add.at(F, j, g)
    F /= n[:, None]
    k = n >= 2
    return T[k], F[k].reshape(k.sum(), *f.shape[1:]), DT


def filt(t, F, D, dt):
    """baseline minus in-transit mean at every step of a 10-minute grid"""
    f = F.reshape(len(F), -1).astype(float)
    T = np.arange(t[0], t[-1], DT)
    tc = t.mean()
    cs = lambda x: np.concatenate([np.zeros((1,) + x.shape[1:]), x.cumsum(0)])
    o = np.ones(len(t))
    x = t - tc
    C = dict(n=cs(o), x=cs(x), xx=cs(x * x), f=cs(f), xf=cs(x[:, None] * f))
    ii = lambda a, b: (np.searchsorted(t, T + a), np.searchsorted(t, T + b))
    h = max(0.42 * D, 0.6 * dt)
    A = [ii(-h, h)]
    O = [ii(-2.2 * D - dt / 2, -0.75 * D - dt / 4), ii(0.75 * D + dt / 4, 2.2 * D + dt / 2)]
    S = lambda k, L: sum(C[k][j] - C[k][i] for i, j in L)
    n1 = S("n", A)
    no = [C["n"][j] - C["n"][i] for i, j in O]
    want = 1.45 * D / dt
    good = (
        (n1 >= max(1, 0.5 * 2 * h / dt * 0.9)) & (no[0] >= max(2, 0.4 * want)) & (no[1] >= max(2, 0.4 * want))
    )
    n = S("n", O)
    sx = S("x", O)
    sxx = S("xx", O)
    sf = S("f", O)
    sxf = S("xf", O)
    det = n * sxx - sx**2
    det = np.where(det > 0, det, np.inf)
    b1 = (n[:, None] * sxf - sx[:, None] * sf) / det[:, None]
    b0 = (sf - b1 * sx[:, None]) / np.maximum(n, 1)[:, None]
    xm = S("x", A) / np.maximum(n1, 1)
    d = b0 + b1 * xm[:, None] - S("f", A) / np.maximum(n1, 1)[:, None]
    d[~good] = np.nan
    return T, d, good


def sector(tic, b, cut, D, rad=150):
    p = load(b, cut)
    t, F, dt = bin10(p["t"], p["f"])
    year = 2015 + (t.mean() + 2457000 - 2457023.5) / 365.25
    g = gaia(tic, year, rad)
    sh = F.shape[1:]
    M = np.nanmedian(F, 0)
    fin = np.isfinite(M) & (np.abs(M) > 0)
    x0, y0 = p["wcs"].all_world2pix(g.ra1, g.de1, 0)
    near = (x0 > -5) & (x0 < sh[1] + 4) & (y0 > -5) & (y0 < sh[0] + 4)
    g = g[near].reset_index(drop=True)
    x0, y0 = x0[near], y0[near]
    R = prf(p["cam"], p["ccd"], p["sector"], p["col"] + x0[0], p["row"] + y0[0])
    rel = np.nan_to_num(10 ** (-0.4 * (g["T"].values - g["T"].values[0])))
    br = np.where(rel > rel[0] * 0.002)[0]
    w = 1 / np.sqrt(np.maximum(M, 0) + 0.002 * np.nanmax(M) + 1e-3)

    def scene(dx, dy):
        return sum(rel[i] * R.locate(x0[i] + dx, y0[i] + dy, sh) for i in br)

    def fitc(v, out=False):
        H = np.stack([scene(*v)[fin], np.ones(fin.sum())], 1) * w[fin][:, None]
        y = M[fin] * w[fin]
        c, *_ = np.linalg.lstsq(H, y, rcond=None)
        e = ((y - H @ c) ** 2).sum()
        return (c, e / (y**2).sum()) if out else e

    o = minimize(
        lambda v: fitc(v) + 1e3 * max(0, np.hypot(*v) - 1.5),
        (0, 0),
        method="Nelder-Mead",
        options=dict(xatol=0.003, fatol=1e-6, maxiter=200),
    )
    (F0, bg), rs = fitc(o.x, True)
    m = np.stack([F0 * rel[i] * R.locate(x0[i] + o.x[0], y0[i] + o.x[1], sh)[fin] for i in range(len(g))])
    T, d, good = filt(t, np.nan_to_num(F), D, dt)
    d = d[:, fin.ravel()]
    z = d[good]
    s = 1.4826 * np.median(np.abs(z - np.median(z, 0)), 0)
    keep = (np.abs(z - np.median(z, 0)) < 6 * s).all(1)
    keep = keep if keep.mean() > 0.5 else np.ones(len(z), bool)
    c = np.cov(z[keep].T)
    v = np.diag(c).copy()
    C = 0.9 * c + 0.1 * np.diag(v) + np.diag(1e-6 * v)
    C = C + 1e4 * v.max() * np.ones_like(C)
    # every star with NASA's response, pixels weighted one by one, sky offset free
    w1 = 1 / v
    m1 = m - (m * w1).sum(1, keepdims=True) / w1.sum()
    W = m1 * w1
    a = np.full((len(T), len(g)), np.nan)
    a[good] = z @ W.T
    BB = W @ m1.T
    # the target with its own image (mean image less sky and neighbours), pixels weighted with their covariance
    own = M[fin] - bg - m[1:].sum(0)
    k = (m[0] > 0.02 * m[0].max()) & (m[0] > 0.7 * m.sum(0))
    k = k if k.sum() >= 3 else m[0] >= np.sort(m[0])[-3]
    Wo = np.linalg.solve(C[np.ix_(k, k)], own[k])
    e = np.full(len(T), np.nan)
    e[good] = z[:, k] @ Wo
    Be = float(Wo @ own[k])
    bkp = np.array([R.locate(x0[0] + o.x[0], y0[0] + o.x[1], sh)])[0] < 0.002
    sky = (
        np.nanmedian(np.where(fin, F, np.nan).reshape(len(F), -1)[:, bkp.ravel()], 1)
        if bkp.sum() > 5
        else np.zeros(len(F))
    )
    ms = np.nanmedian(sky)
    es = 1.4826 * np.nanmedian(np.abs(sky - ms)) + 1e-9
    hot = np.interp(T, t, ((sky - ms) / es > 10).astype(float))
    for q in (a, e):
        q[hot > 0] = np.nan
    out = dict(
        T=T,
        a=a.astype(np.float32),
        B=BB,
        e=e,
        Be=Be,
        src=g.source_id.astype(str).values,
        mag=g["T"].values,
        sep=g.sep.values,
        shift=o.x,
        resid=rs,
        F0=F0,
        sector=p["sector"],
        dt=dt,
        hot=hot > 0,
    )
    # plain sum over an aperture: the official one, or the pixels where the target gives most of the light
    tgt = R.locate(x0[0] + o.x[0], y0[0] + o.x[1], sh)
    ap = ((p["ap"] & 2) > 0) if p["ap"] is not None else tgt > 0.03
    frac = (F0 * tgt[ap]).sum()
    q = np.full(len(T), np.nan)
    q[good] = d[good][:, ap[fin]].sum(1) / frac
    q[hot > 0] = np.nan
    out["sap"] = q
    out["share"] = frac / (M[ap] - bg).sum()  # of the light in this aperture that comes from the target
    # thruster firings
    out["fire"] = p["tall"][(p["q"] & 32 > 0) & np.isfinite(p["tall"])]
    # sky level
    bk = (
        np.nanmedian(np.where(fin, F, np.nan).reshape(len(F), -1)[:, (tgt < 0.002)[...].ravel()], 1)
        if (tgt < 0.002).sum() > 5
        else np.full(len(F), np.nan)
    )
    out["tb"], out["bk"] = t, bk
    return out


def job(a):
    tic, D, di, sec, key = a
    o = f"{paths.WORK}out/px_{tic}_{di}_{sec}.pkl"
    if os.path.exists(o):
        return 1
    try:
        q = f"{paths.WORK}tpf/{tic}_{sec}.fits"
        b = (
            open(key, "rb").read()
            if key.startswith(paths.WORK + "cut/")
            else (open(q, "rb").read() if os.path.exists(q) else web(B + key.replace("_lc.fits", "_tp.fits")))
        )
        r = sector(tic, b, key.startswith(paths.WORK + "cut/"), D)
        pickle.dump(r, open(o + ".t", "wb"))
        os.rename(o + ".t", o)
        return 1
    except Exception:
        print(tic, sec, traceback.format_exc()[-300:], flush=True)
        return 0


if __name__ == "__main__":
    s = pd.read_parquet(paths.SIGNALS)
    K = pd.read_parquet(paths.READ)
    K = K[K.tic.isin(s.tic)]
    kind = sys.argv[1]
    J = []
    for x in s[s.kind == kind].itertuples():
        D = fold.DUR[x.d] * DT
        L = [(k.sector, k.key) for k in K[K.tic == x.tic].itertuples()]
        if len(L) > 12 and kind != paths.NEW:
            L = L[:: len(L) // 12 + 1]
        L += [(int(f.split("_")[-1][:-5]), f) for f in sorted(glob.glob(f"{paths.WORK}cut/{x.tic}_*.fits"))]
        J += [(x.tic, D, x.d, a, b) for a, b in L]
    print(len(J), flush=True)
    with cf.ProcessPoolExecutor(4) as ex:
        print(sum(ex.map(job, J)), "done")
