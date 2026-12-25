"""Size and orbit of each finalist: period and date from all the data (2-minute, plus the unseen sectors when they exist),
then planet radius and impact parameter on the folded transit, with the density of the star known to 15%.
usage: fit.py signals.parquet out.parquet"""

import sys, warnings, traceback, numpy as np, pandas as pd, concurrent.futures as cf, batman

warnings.filterwarnings("ignore")
import fold, vet, vet_all, gp, pipeline as pl, sheet, confirm

DT = fold.DT


def model(t, P, rp, b, M, R, rho=1.0):
    p = batman.TransitParams()
    p.t0 = 0.0
    p.per = P
    p.rp = rp
    p.a = ((M * (P / 365.25) ** 2) ** (1 / 3) / (0.00465047 * R)) * rho ** (1 / 3)
    p.inc = np.degrees(np.arccos(min(b / p.a, 1)))
    p.ecc = 0.0
    p.w = 90.0
    p.u = [0.25, 0.28]
    p.limb_dark = "quadratic"
    return batman.TransitModel(p, t, supersample_factor=5, exp_time=DT).light_curve(p) - 1


def even(x, clock, t0):
    """evidence of each sector moved from its true times to the even grid that fold.exact assumes (they differ by up to 4 minutes)"""
    i = np.arange(x.shape[1]) * DT
    return np.stack([np.interp(s + i, c, v) for v, c, s in zip(x, clock, t0)])


def one(a):
    tic, P, ep, d, seen, use = a
    o = dict(tic=tic, P0=P)
    try:
        S, _ = vet_all.star()
        s = S.loc[tic]
        R = float(s.RADIUS)
        M = float(np.clip(R, 0.09, 0.65))
        F, X, t0, sec = vet_all.data(tic)
        D = fold.DUR[d] * DT
        tr = t0.min()
        A, B = pl.clean(*pl.ab_net(vet_all.model("final", int(tic % 2)), F, X), F)
        C = vet_all.clock(tic)
        A, B = (even(x[:, d].astype(float), C, t0) for x in (A, B))
        Q = []
        if use:
            for q in (confirm.get(tic, k) for k in range(1, 99) if k not in seen):
                if q is not None:
                    Q.append(confirm.matched(q[1], q[2], P, ep, D))
        ends = [x[0] for x in Q] + [t0.min(), t0.max() + 27]
        c0 = ep + np.round((np.mean(ends) - ep) / P) * P
        far = (max(ends) - min(ends) + 30) / 2 / P + 3
        inn = (t0.max() + 27 - t0.min()) / P
        st = 0.1 * D / far
        w = 1.5 * D / max(inn, 3)
        ps = P + np.arange(-min(600, np.ceil(w / st)), min(600, np.ceil(w / st)) + 1) * st
        es = np.arange(-6, 7) * DT / 2
        L = np.full((len(ps), len(es)), -1e9)
        n = np.array([len(x[1]) for x in Q]) if Q else None
        if Q:
            AA = np.zeros((len(Q), n.max()))
            BB = AA.copy()
            T = np.array([x[0] for x in Q])
            [
                AA.__setitem__((i, slice(0, n[i])), x[1]) or BB.__setitem__((i, slice(0, n[i])), x[2])
                for i, x in enumerate(Q)
            ]
        k0 = np.round((ep - c0) / P)
        for i, p in enumerate(ps):
            for j, x in enumerate(es):
                e = c0 + x
                a_, b_, _, _ = fold.exact(A, B, t0, p, (e - tr) % p)
                if Q:
                    z, v = confirm.total(AA, BB, T, n, np.array([p]), np.array([e]), np.zeros(1), 0.0)
                    a_, b_ = a_ + v[1] * v[2], b_ + v[2]
                if b_ > 0:
                    L[i, j] = a_ * abs(a_) / b_ / 2
        i, j = np.unravel_index(L.argmax(), L.shape)
        W = np.exp(L - L.max())
        W /= W.sum()
        pm = (W.sum(1) * ps).sum()
        em = (W.sum(0) * es).sum()
        sp = np.sqrt((W.sum(1) * (ps - pm) ** 2).sum())
        se = np.sqrt((W.sum(0) * (es - em) ** 2).sum())
        P1, E1 = ps[i], c0 + es[j]
        t, y, w, k = sheet.folded(F, t0, P1, E1, D, C)
        g = np.abs(t) < 3 * D
        t, y, w = t[g], y[g], w[g]
        e = np.arange(-3 * D, 3 * D + 1e-9, DT if len(F) < 8 and P1 > 8 else DT / 2)
        b = sheet.binned(t, y, w, e)
        tb, yb, wb = b[0], b[1], 1 / b[2] ** 2
        rng = np.random.default_rng(1)
        best = []
        rs = np.sqrt(
            max(-np.average(yb[np.abs(tb) < 0.3 * D], weights=wb[np.abs(tb) < 0.3 * D]), 1e-5)
        ) * np.linspace(0.6, 2.2, 33)
        bs = np.linspace(0, 1, 21)
        sh = np.arange(-3, 4) * DT / 2
        H = []
        for rh in (0.72, 0.85, 1.0, 1.18, 1.38):
            for b0 in bs:
                for r in rs:
                    m = model(tb, P1, r, b0, M, R, rh)
                    for q in sh:
                        mm = np.interp(tb, tb + q, m)
                        c = (wb * (yb - mm)).sum() / wb.sum()
                        H.append((r, b0, rh, ((yb - mm - c) ** 2 * wb).sum() + (np.log(rh) / 0.15) ** 2))
        H = np.array(H)
        ww = np.exp(-(H[:, 3] - H[:, 3].min()) / 2)
        ww /= ww.sum()
        q = lambda x, f: (lambda i: x[i][np.searchsorted(ww[i].cumsum(), f)])(np.argsort(x))
        r50, r16, r84 = [q(H[:, 0], f) for f in (0.5, 0.16, 0.84)]
        aR = (M * (P1 / 365.25) ** 2) ** (1 / 3) / (0.00465047 * R)
        flatchi = (((yb - np.average(yb, weights=wb)) ** 2) * wb).sum() - H[:, 3].min()
        err = lambda x: R / 0.0091577 * x
        return dict(
            o,
            P=P1,
            P_err=max(sp, st / 3),
            T0=E1,
            T0_err=max(se, DT / 6),
            rprs=r50,
            Rp=err(r50),
            Rp_lo=err(np.hypot(r50 - r16, 0.05 * r50)),
            Rp_hi=err(np.hypot(r84 - r50, 0.05 * r50)),
            b=q(H[:, 1], 0.5),
            b_lo=q(H[:, 1], 0.16),
            b_hi=q(H[:, 1], 0.84),
            chi=H[:, 3].min(),
            nbin=len(tb),
            dchi=flatchi,
            Teq=float(s.TEFF) * np.sqrt(1 / (2 * aR)),
            insol=(float(s.TEFF) / 5772) ** 4 / (aR / 215.03 * 1) ** 2 / 1.0
            if False
            else (R**2 * (float(s.TEFF) / 5772) ** 4) / ((aR * R * 0.00465047) ** 2),
            a_au=aR * R * 0.00465047,
            used_new=len(Q),
        )
    except Exception:
        return dict(o, err=traceback.format_exc()[-500:])


if __name__ == "__main__":
    v = pd.read_parquet(sys.argv[1])
    K = pd.read_parquet("data/todo.parquet")
    K = K[K.tic.isin(v.tic)].groupby("tic").sector.apply(set)
    J = [
        (int(x.tic), float(x.P), float(x.ep), int(x.d), K.get(x.tic, set()), bool(getattr(x, "use", False)))
        for x in v.itertuples()
    ]
    with cf.ProcessPoolExecutor(4) as ex:
        r = list(ex.map(one, J))
    o = pd.DataFrame(r)
    o.to_parquet(sys.argv[2])
    print(len(o), "errors", o.err.dropna().head(2).tolist() if "err" in o else 0)
