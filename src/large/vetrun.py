"""Checks of the periodic signals of the large run, one shard at a time (light curves), and the pixel test, one signal at a time."""

import os, json, time, traceback, warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
NB = 4200


def harmonic(P, Q, tol=0.01):
    r = P / Q
    return any(abs(r / (a / b) - 1) < tol for a in range(1, 6) for b in range(1, 6))


def picks(p, thr):
    """first peak of each star, and the other peaks above the threshold that are not a harmonic of a stronger one"""
    p = p[p.S >= thr].sort_values(["tic", "S"], ascending=[True, False])
    out = []
    for tic, g in p.groupby("tic", sort=False):
        kept = []
        for x in g.itertuples():
            if not any(harmonic(x.P, y) for y in kept):
                kept.append(x.P)
                out.append(x.Index)
    return p.loc[out]


def blank(A, B, t, P, ep, D):
    """remove one signal from the coefficients: every bin whose window touches its transits. t: true time of every bin (nsec, n), D in days"""
    import fold2

    ph = np.abs((t - ep + P / 2) % P - P / 2)
    A, B = A.copy(), B.copy()
    for k in range(A.shape[1]):
        m = ph < 0.75 * D + fold2.DUR[k] * fold2.DT / 2
        A[:, k][m] = 0
        B[:, k][m] = 0
    return A, B


def second(V, i, star, thr, res="res", scr=False, npass=3):
    """search again after removing the strongest signal, up to npass times. The first search keeps five peaks, often all of the same signal"""
    import stages, grid, fold2

    o = f"{V}/{res}/{i:04d}.p2.parquet"
    if os.path.exists(o):
        return pd.read_parquet(o)
    p = pd.read_parquet(f"{V}/{res}/{i:04d}.p.parquet")
    p = p[(p["rank"] == 0) & (p.S >= thr)]
    z = np.load(f"{V}/ab/{i:04d}.npz")
    a, b, s = z["a"], z["b"], z["s"].astype(float)
    M = pd.read_parquet(f"{V}/lc/{i:04d}.parquet")
    G = M.groupby("tic").indices
    out = []
    for r in p.itertuples():
        g = G[r.tic]
        g = g[np.argsort(M.t0.values[g])]
        q = star.loc[r.tic]
        S = s[g][:, None, None]
        A, B = (a[g] / S).astype(np.float32), (b[g] / S**2).astype(np.float32)
        t0 = M.t0.values[g].astype(float)
        if scr:
            k = stages.order(r.tic, len(g), NB)
            A, B = (np.stack([Y[j][:, k[j]] for j in range(len(g))]) for Y in (A, B))
        tb = t0[:, None] + np.arange(NB) * fold2.DT
        gone = [(float(r.P), float(r.ep), float(fold2.DUR[int(r.d)] * fold2.DT))]
        for n in range(1, npass + 1):
            A, B = blank(A, B, tb, *gone[-1])
            x, _, _ = fold2.find(A, B, t0, grid.mass(q.RADIUS, q.TEFF, q.LOGG), float(q.RADIUS), thr=thr)
            if not len(x) or x[0][0] < thr:
                break
            x = x[0]
            out.append(
                dict(
                    tic=r.tic,
                    nsec=len(g),
                    rank=10 * n,
                    S=x[0],
                    P=x[1],
                    ep=x[2] + t0.min(),
                    d=int(x[3]),
                    dep=x[4],
                    nt=int(x[5]),
                    share=x[6],
                    rm=x[7],
                    Sl=x[8],
                    chi=x[9],
                    gone=json.dumps(gone),
                )
            )
            gone.append((float(x[1]), float(x[2] + t0.min()), float(fold2.DUR[int(x[3])] * fold2.DT)))
    d = pd.DataFrame(out) if out else pd.DataFrame(columns=["tic", "P"])
    d.to_parquet(o)
    return d


def shard(V, i, star, thr, res="res", scr=False, extra=None):
    """extra: table of signals to check instead of the peaks (tic, P, ep, d, and optionally gone: signals to remove first)"""
    import torch, stages, grid, vet2, fold2

    torch.set_num_threads(1)
    o = f"{V}/{res}/{i:04d}.v.parquet"
    if os.path.exists(o) and extra is None:
        return i, 0, 0.0
    t = time.time()
    if extra is None:
        p = pd.read_parquet(f"{V}/{res}/{i:04d}.p.parquet")
        p = picks(p, thr) if "P" in p else p[:0]
    else:
        p = extra
    out = []
    if len(p):
        z = np.load(f"{V}/ab/{i:04d}.npz")
        a, b, s = z["a"], z["b"], z["s"].astype(float)
        f, h, x = stages.load(V, i)
        M = pd.read_parquet(f"{V}/lc/{i:04d}.parquet")
        G = M.groupby("tic").indices
    for r in p.itertuples():
        try:
            g = G[r.tic]
            g = g[np.argsort(M.t0.values[g])]
            q = star.loc[r.tic]
            R, Ms = float(q.RADIUS), grid.mass(q.RADIUS, q.TEFF, q.LOGG)
            S = s[g][:, None, None]
            A, B = (a[g] / S).astype(np.float32), (b[g] / S**2).astype(np.float32)
            F = np.concatenate([f[g][:, None], f[g][:, None] + h[g].astype(np.float32)], 1)
            X = x[g].astype(np.float32)
            t0 = M.t0.values[g].astype(float)
            mix, tt = (lambda A: A), None
            if scr:
                k = stages.order(r.tic, len(g), NB)
                mix = lambda A: np.stack([A[j][..., k[j]] for j in range(len(g))])
                tt = np.empty(k.shape)
                for j in range(len(g)):
                    tt[j, k[j]] = t0[j] + np.arange(NB) * fold2.DT
            A, B = mix(A), mix(B)
            gone = json.loads(getattr(r, "gone", "[]"))
            tb = t0[:, None] + np.arange(NB) * fold2.DT
            for P_, e_, D_ in gone:
                A, B = blank(A, B, tb, P_, e_, D_)
                F[
                    np.broadcast_to(
                        (np.abs(((tb if tt is None else tt) - e_ + P_ / 2) % P_ - P_ / 2) < 0.75 * D_)[
                            :, None
                        ],
                        F.shape,
                    )
                ] = np.nan
            c = dict(
                tic=r.tic,
                P=r.P,
                ep=r.ep,
                d=int(r.d),
                shard=i,
                nsec=len(g),
                rank=getattr(r, "rank", 0),
                score=getattr(r, "S", np.nan),
                rm=getattr(r, "rm", np.nan),
                share=getattr(r, "share", np.nan),
                Sl=getattr(r, "Sl", np.nan),
            )
            v = vet2.check(A, B, F, X, t0, M.sector.values[g], r.P, r.ep, int(r.d), Ms, R, tt)
            if v is None:
                out.append(dict(c, err="too few transits"))
                continue
            c.update({k_: w for k_, w in v.items() if k_ != "sect"})
            c["sectors"] = ",".join(f"{u}:{w * 1e6:.0f}+-{e * 1e6:.0f}" for u, w, e in v["sect"])
            best = 0
            for win in (73, 433):
                a_, b_, s_ = stages.matched(torch.tensor(F), win)
                m = stages.mask(torch.tensor(F[:, 0]))
                s_ = s_[..., None]
                a_, b_ = (
                    mix((y.masked_fill(m, 0).nan_to_num(0, 0, 0)).numpy().astype(np.float32))
                    for y in (a_ / s_, b_ / s_**2)
                )
                for j in range(max(0, int(r.d) - 1), min(len(fold2.DUR), int(r.d) + 2)):
                    for e in (r.ep - t0.min()) + np.arange(-3, 4) * fold2.DT:
                        u, w, n, _ = fold2.exact(a_[:, j], b_[:, j], t0, r.P, e % r.P)
                        best = max(best, u / np.sqrt(w) if w > 0 else 0)
            c["S_med"] = best
            out.append(c)
        except Exception:
            out.append(dict(tic=r.tic, P=r.P, err=traceback.format_exc()[-400:]))
    d = pd.DataFrame(out)
    if extra is None:
        (d if len(d) else pd.DataFrame(columns=["tic", "P"])).to_parquet(o)
    return (i, len(d), time.time() - t) if extra is None else d


def pix(a):
    """difference images: which star of the catalogue makes the dip. a: tic, P, ep, D (days), ra, dec, Tmag, [(sector, key)]"""
    import diffimage, tic_catalog

    tic, P, ep, D, ra, de, Tm, K = a
    o = dict(tic=tic, P=P)
    try:
        R, st, err = [], None, ""
        for sec, key in K:
            try:
                r = diffimage.difference(key, P, ep, D)
            except Exception as e:
                err = repr(e)[:100]
                continue
            if r is None:
                continue
            if st is None:
                st = tic_catalog.around(
                    ra, de, tic, Tm, 2000 + (int(sec) * 27 + 1325 - 27 + 2457000 - 2451545) / 365.25
                )
            R.append(
                (
                    sec,
                    diffimage.locate(r, st.ra[0], st.dec[0], st[["ra", "dec", "Tmag"]].values.astype(float)),
                )
            )
        if not R:
            return dict(o, pix_n=0, pix_err=err)
        w = np.array([z["snr"] for _, z in R]) ** 2
        chi = np.sum([z["chi"] for _, z in R], 0)
        j = int(chi.argmin())
        T = st.Tmag.values.astype(float)
        dep = np.array([z["depth"] for _, z in R])
        Dp = (dep * w[:, None]).sum(0) / w.sum()
        dx = float(sum(q * z["dx"] for q, (_, z) in zip(w, R)) / w.sum())
        dy = float(sum(q * z["dy"] for q, (_, z) in zip(w, R)) / w.sum())
        return dict(
            o,
            pix_n=len(R),
            pix_snr=float(np.sqrt(w.sum())),
            pix_dx=dx,
            pix_dy=dy,
            pix_off=float(np.hypot(dx, dy)),
            pix_dchi=float(chi[0] - chi.min()),
            pix_best=int(st.ID[j]),
            pix_best_sep=float(st.sep[j]),
            pix_best_T=float(T[j]),
            pix_best_depth=float(Dp[j]),
            pix_depth=float(Dp[0]),
            pix_free=float(chi[0] - sum(z["chi_free"] for _, z in R)),
            contam=float((10 ** (-0.4 * (T[1:] - T[0])))[st.sep.values[1:] < 42].sum()),
            nstar=len(st),
        )
    except Exception:
        return dict(o, pix_err=traceback.format_exc()[-300:])
