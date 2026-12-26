"""Automatic checks on one periodic signal. Every number is measured on the light curve itself, with the network's likelihood
coefficients (a,b) and, for shapes and star position, on a simply flattened light curve."""

import numpy as np, pandas as pd, fold2 as fold, gp

DT = fold.DT


def flat(f, win=145, mask=None):
    g = f.copy()
    if mask is not None:
        g[mask] = np.nan
    m = (
        pd.Series(g)
        .rolling(win, center=True, min_periods=12)
        .median()
        .interpolate(limit_direction="both")
        .values
    )
    return (1 + f) / (1 + m) - 1


def phase(t, P, ep):
    return (t - ep + P / 2) % P - P / 2


def rotation(F, t0, P=None, ep=None, D=0, tt=None):
    """strongest period of the star's own variability, 0.1 to 13 d, median over sectors, with its amplitude"""
    o = []
    for s_, f in enumerate(F):
        ok = np.isfinite(f)
        if P:
            ok &= (
                np.abs(phase(t0[s_] + np.arange(len(f)) * DT if tt is None else tt[s_], P, ep)) > 0.7 * D
            )  # the transits themselves are left out
        if ok.sum() < 300:
            continue
        y = np.where(ok, f, 0.0)
        lo, hi = np.nanpercentile(f, [1, 97])
        y = np.clip(y, lo, hi)
        y[~ok] = 0
        y[ok] -= y[ok].mean()
        n = 1 << 16
        p = np.abs(np.fft.rfft(y, n)) ** 2
        fr = np.fft.rfftfreq(n, DT)
        k = (fr > 1 / 13) & (fr < 10)
        i = np.argmax(p * k)
        o.append(
            (1 / fr[i], 2 * np.sqrt(p[i]) / ok.sum(), p[i] * 2 / ok.sum() / max((y[ok] ** 2).sum(), 1e-12))
        )
    return np.median(np.array(o), 0) if o else (np.nan,) * 3


def check(A, B, F, X, t0, sect, P, ep, d, M, R, tt=None):
    """ep absolute. returns a dict. tt: time of every bin of F and X, for the scrambled control"""
    A, B = A.astype(float), B.astype(float)
    n = F.shape[2]
    D = fold.DUR[d] * DT
    tr = t0.min()
    e = fold.events(A, B, t0, d, P, (ep - tr) % P)
    if len(e) < 2:
        return None
    a, b = e[:, 3], e[:, 4]
    S = a.sum() / np.sqrt(b.sum())
    x = a.sum() / b.sum()
    r = dict(S=S, dep=x, nt=len(e), chi=((a - x * b) ** 2 / b).sum() / (len(e) - 1))
    k = np.round((t0[e[:, 0].astype(int)] + e[:, 2] * DT - ep) / P).astype(int)
    q = []
    for z in (0, 1):
        u = k % 2 == z
        q.append((a[u].sum() / b[u].sum(), 1 / b[u].sum()) if u.any() else (np.nan, np.inf))
    r.update(odd=q[1][0], even=q[0][0], oe_sig=abs(q[0][0] - q[1][0]) / np.sqrt(q[0][1] + q[1][1]))
    s = e[:, 0].astype(int)
    ds = [(sect[i], a[s == i].sum() / b[s == i].sum(), 1 / np.sqrt(b[s == i].sum())) for i in np.unique(s)]
    r["sect"] = ds
    r["sect_chi"] = float(np.sum([((v - x) / w) ** 2 for _, v, w in ds]) / max(len(ds) - 1, 1))
    r["nsect_det"] = sum(v / w > 1.5 for _, v, w in ds)
    # the same period at every other phase: secondary eclipse, and how unusual the main dip is
    m = max(1, fold.DUR[d] // 4)
    ph = np.arange(0, P, m * DT)
    z = np.array([fold.exact(A[:, d], B[:, d], t0, P, (ep - tr + p) % P)[:2] for p in ph])
    sn = z[:, 0] / np.sqrt(z[:, 1] + 1e-9)
    far = np.minimum(ph, P - ph) > 1.5 * D
    r.update(
        sec_S=sn[far].max() if far.any() else 0,
        sec_ph=(ph[far][sn[far].argmax()] / P) if far.any() else np.nan,
        neg_S=-sn[far].min() if far.any() else 0,
        rms_S=sn[far].std() if far.any() else np.nan,
    )
    if far.any():
        i = np.where(far)[0][sn[far].argmax()]
        r["sec_dep"] = z[i, 0] / z[i, 1]
    # shape on the flattened light curve
    T, Y, W, C1, C2, BK = [], [], [], [], [], []
    for i in range(len(F)):
        t = t0[i] + np.arange(n) * DT if tt is None else tt[i]
        ph = phase(t, P, ep)
        inn = np.abs(ph) < 0.75 * D
        f = F[i, 0].astype(float)
        y = flat(f, mask=inn)
        sg = gp.noise(f)
        k = np.isfinite(y)
        near = np.abs(ph) < 4 * D
        g = k & near
        T.append(ph[g])
        Y.append(y[g])
        W.append(np.full(g.sum(), 1 / sg**2))
        for L, c in ((C1, 1), (C2, 2), (BK, 0)):
            v = X[i, c].astype(float)
            v = np.where(k, v, np.nan)
            v = (
                v
                - pd.Series(np.where(inn, np.nan, v))
                .rolling(73, center=True, min_periods=10)
                .median()
                .interpolate(limit_direction="both")
                .values
            )
            i1 = np.isfinite(v) & (np.abs(ph) < 0.45 * D)
            i0 = np.isfinite(v) & (np.abs(ph) > 0.9 * D) & near
            if i1.sum() > 3 and i0.sum() > 10:
                L.append(
                    (
                        v[i1].mean() - v[i0].mean(),
                        1.4826
                        * np.median(np.abs(v[i0] - np.median(v[i0])))
                        * np.sqrt(1 / i1.sum() + 1 / i0.sum()),
                    )
                )
    T, Y, W = map(np.concatenate, (T, Y, W))

    def comb(L):
        L = np.array(L).reshape(-1, 2)
        w = 1 / L[:, 1] ** 2
        return float((L[:, 0] * w).sum() / np.sqrt(w.sum())) if len(L) else np.nan

    r.update(cx=comb(C1), cy=comb(C2), bkg=comb(BK))
    best = None  # trapezoid: full duration, flat fraction
    for dd in D * np.array([0.5, 0.65, 0.8, 1, 1.2, 1.45, 1.75, 2.1]):
        for fl in (0, 0.25, 0.5, 0.7, 0.85):
            for sh in D * np.array([-0.25, 0, 0.25]):
                h = np.clip((dd / 2 - np.abs(T - sh)) / (dd / 2 * (1 - fl)), 0, 1)
                o = np.abs(T - sh) > 0.5 * dd
                w = W
                c0 = (w * Y)[o].sum() / w[o].sum()
                yy = Y - c0
                dep = -(w * yy * h).sum() / max((w * h * h).sum(), 1e-9)
                c = (w * (yy + dep * h) ** 2).sum()
                if best is None or c < best[0]:
                    best = (c, dd, fl, dep, sh)
    r.update(
        T14=best[1] * 24,
        flat=best[2],
        trap=best[3],
        Tmax=fold.tmax(np.array([P]), M, R)[0] * 24,
        rp=np.sqrt(max(best[3], 0)) * R / 0.0091577,
    )
    pr, amp, pw = rotation(F[:, 0], t0, P, ep, max(D, best[1]), tt)
    r.update(Prot=pr, Arot=amp, pw=pw)
    r["rot"] = min(abs(P / (pr * q) - 1) for q in (0.25, 1 / 3, 0.5, 1, 2, 3))
    return r


def nasa(T, tic, P, T0, D):
    """does NASA's pipeline report the same signal? returns the best matching line"""
    c = T[T.tic == tic]
    best = None
    for x in c.itertuples():
        for m in (1, 0.5, 2, 1 / 3, 3):
            if abs(x.P / (P * m) - 1) < 0.004:
                if best is None or x.mes > best["nasa_mes"]:
                    best = dict(nasa_P=x.P, nasa_mes=x.mes, nasa_run=x.run, toi=x.toi, nasa_eb=x.eb, ratio=m)
    t = c.toi.dropna().unique()
    s = c.star_toi.dropna().unique()
    return dict(best or {}, star_toi=",".join(s), tois=",".join(t), n_nasa=len(c))
