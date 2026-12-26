"""Own photometry of one sector from its pixels: best aperture, sky and pointing removed together with the slow changes of the star.
Returns the evidence (A,B) of a dip of length D on a 10-minute grid. The predicted dates are not used anywhere."""

import os, sys

os.environ["OMP_NUM_THREADS"] = "1"
import paths
import starpix, fold, glob, pickle, traceback, concurrent.futures as cf, numpy as np, pandas as pd

DT = starpix.DT


def basis(t, k):
    e = []
    seg = np.concatenate([[0], np.where(np.diff(t) > 0.5)[0] + 1, [len(t)]])
    for a, b in zip(seg[:-1], seg[1:]):
        if b - a < 3:
            e.append(np.eye(len(t))[:, a:b])
            continue
        n = max(2, int(np.ceil((t[b - 1] - t[a]) / k)) + 1)
        kn = np.linspace(t[a], t[b - 1] + 1e-6, n)
        h = kn[1] - kn[0]
        x = np.clip(1 - np.abs(t[a:b, None] - kn[None]) / h, 0, 1)
        x = x * x * (3 - 2 * x)
        m = np.zeros((len(t), n))
        m[a:b] = x
        e.append(m)
    return np.concatenate(e, 1)


def fit(y, X, w, it=6):
    k = w > 0
    for _ in range(it):
        c = np.linalg.lstsq(
            np.vstack([X[k], 1e-6 * np.eye(X.shape[1])]),
            np.concatenate([y[k], np.zeros(X.shape[1])]),
            rcond=None,
        )[0]
        r = y - X @ c
        s = 1.4826 * np.median(np.abs(r[k] - np.median(r[k])))
        n = (w > 0) & (r < 3.5 * s) & (r > -6 * s)
        if (n == k).all():
            break
        k = n
    return r, (w > 0) & (r < 4 * s), s


def evidence(t, r, k, D, dt):
    T = np.arange(t[0], t[-1], DT)
    tt, y = t[k], -r[k]
    c = np.concatenate([[0], y.cumsum()])
    i, j = np.searchsorted(tt, T - D / 2), np.searchsorted(tt, T + D / 2)
    m = j - i
    full = D / dt
    ok = m >= max(1, 0.5 * full)
    v = np.where(ok, (c[j] - c[i]) / np.maximum(m, 1), np.nan)
    s = 1.4826 * np.median(np.abs(y - np.median(y)))
    hw = 0.3
    a0, a1 = np.searchsorted(tt, T - hw), np.searchsorted(tt, T + hw)
    dd = np.concatenate([[0], np.minimum(np.abs(y), 12 * s).cumsum()])
    loc = (dd[a1] - dd[a0]) / np.maximum(a1 - a0, 1) * 1.2533 / s
    loc = np.where(a1 - a0 >= 6, np.maximum(loc, 1.0), 9.0)
    loc = np.where(loc > 1.35, loc, 1.0)
    e = max(1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))), s / np.sqrt(max(full, 1)))
    return T, np.where(ok, v / (e * loc) ** 2, 0), np.where(ok, 1 / (e * loc) ** 2, 0), e


def phot(tic, b, cut, D, rad=100):
    p = starpix.load(b, cut)
    tot = np.nansum(p["f"], (1, 2))
    lo = pd.Series(tot).rolling(301, center=True, min_periods=20).median().values
    k = tot > lo - 0.1 * np.abs(np.median(tot))
    hp = tot - pd.Series(tot).rolling(9, center=True, min_periods=3).median().values
    b0 = np.abs(hp) > 12 * 1.4826 * np.median(np.abs(hp))
    k &= ~(np.convolve(b0, np.ones(3), "same") > 0) if b0.mean() < 0.03 else True
    t, F, dt = starpix.bin10(p["t"][k], p["f"][k])
    year = 2015 + (t.mean() + 2457000 - 2457023.5) / 365.25
    g = starpix.gaia(tic, year, rad)
    sh = F.shape[1:]
    M = np.nanmedian(F, 0)
    x, y = p["wcs"].all_world2pix(g.ra1, g.de1, 0)
    n = (x > -4) & (x < sh[1] + 3) & (y > -4) & (y < sh[0] + 3)
    g, x, y = g[n].reset_index(drop=True), x[n], y[n]
    R = starpix.prf(p["cam"], p["ccd"], p["sector"], p["col"] + x[0], p["row"] + y[0])
    rel = np.nan_to_num(10 ** (-0.4 * (g["T"].values - g["T"].values[0])))
    m = np.stack([a * R.locate(u, v, sh) for a, u, v in zip(rel, x, y)])
    fin = np.isfinite(M) & (M != 0)
    bgp = fin & (m.sum(0) < np.quantile(m.sum(0)[fin], 0.35))
    F = np.nan_to_num(F)
    sky = np.median(F[:, bgp], 1)
    ms = np.median(sky)
    es = 1.4826 * np.median(np.abs(sky - ms)) + 1e-9
    w = ((sky - ms) / es < 12).astype(float)
    if w.sum() < 200:
        w = np.ones(len(t))
    Q = F - sky[:, None, None]
    H = np.stack([m.sum(0)[fin], np.ones(fin.sum())], 1)
    F0 = np.linalg.lstsq(H, np.median(Q[w > 0], 0)[fin], rcond=None)[0][0]
    want = 1.5e4 * 10 ** (-0.4 * (g["T"].values[0] - 10))
    if not want / 2 < F0 < want * 2:
        return dict(sector=p["sector"], bad=f"star not on good pixels: flux {F0:.0f} for {want:.0f} expected")
    S = basis(t, 1.0)
    best = None
    zs = (sky - ms) / es
    for th in (0.5, 0.25, 0.12, 0.06, 0.03):
        ap = fin & (m[0] > th * m[0].max()) & (m[0] > 0.35 * m.sum(0))
        if ap.sum() < 1:
            continue
        tg = F0 * m[0][ap].sum()
        L = Q[:, ap].sum(1)
        if not 0.25 < tg / np.median(L[w > 0]) < 1.15:
            continue
        f = L / np.median(L[w > 0]) - 1
        dil = tg / np.median(L[w > 0])
        o = fin & ~ap
        Z = Q[:, o]
        Z = Z / np.maximum(np.median(np.abs(Z - np.median(Z, 0)), 0), 1e-6)
        Z = np.clip(Z - np.median(Z, 0), -8, 8)
        Z = Z - S @ np.linalg.lstsq(S[w > 0], Z[w > 0], rcond=None)[0]
        U = np.linalg.svd(Z * w[:, None], full_matrices=False)[0][:, :4] * np.sqrt(len(t))
        cen = [
            np.where(w > 0, (Q[:, ap] * c[ap]).sum(1) / np.where(L > 0, L, np.inf), 0)
            for c in np.mgrid[: sh[0], : sh[1]]
        ]
        cen = np.stack(
            [
                np.clip(
                    (c - np.median(c[w > 0]))
                    / (1.4826 * np.median(np.abs(c[w > 0] - np.median(c[w > 0]))) + 1e-9),
                    -6,
                    6,
                )
                for c in cen
            ],
            1,
        )
        for q, E in enumerate(
            (None, U, np.concatenate([U, cen, cen**2, zs[:, None].clip(-12, 12)], 1) if ap.sum() > 2 else U)
        ):
            X = S if E is None else np.concatenate([S, E], 1)
            r, k, s = fit(f, X, w)
            T, A, B, e = evidence(t, r, k, D, dt)
            sc = e / dil
            if best is None or sc < best[0] * (0.97 if q else 1):
                best = (sc, A * dil, B * dil**2, T, dil, int(ap.sum()), q, t[k], r[k] / dil)
    if best is None:
        return dict(sector=p["sector"], bad="no clean aperture")
    sc, A, B, T, dil, na, q, tk, y = best
    return dict(
        T=T, A=A, B=B, err=sc, dil=dil, nap=na, reg=q, sector=p["sector"], dt=dt, F0=F0, time=tk, flux=y
    )


def job(a):
    tic, di, sec, f = a
    o = f"{paths.WORK}out/ph_{tic}_{di}_{sec}.pkl"
    if os.path.exists(o):
        return 1
    try:
        r = phot(tic, open(f, "rb").read(), f.startswith(paths.WORK + "cut/"), fold.DUR[di] * starpix.DT)
        pickle.dump(r, open(o, "wb"))
        return 1
    except Exception:
        print(tic, sec, traceback.format_exc()[-300:], flush=True)
        return 0


if __name__ == "__main__":
    s = pd.read_parquet(paths.SIGNALS)
    J = []
    for x in s[s.kind.isin(sys.argv[1].split(","))].itertuples():
        L = [
            (int(f.split("_")[-1][:-5]), f)
            for d in ("tpf", "cut")
            for f in sorted(glob.glob(f"{paths.WORK}{d}/{x.tic}_*.fits"))
        ]
        if len(L) > 40 and x.kind != paths.NEW:
            L = L[:: len(L) // 40 + 1]
        J += [(x.tic, x.d, a, b) for a, b in L]
    print(len(J), flush=True)
    with cf.ProcessPoolExecutor(4) as ex:
        print(sum(ex.map(job, J)), "done")
