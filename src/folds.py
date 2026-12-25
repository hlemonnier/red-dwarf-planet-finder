"""Transits of each unreported candidate put on top of each other, in the data of the search and in the full-frame data it never read.
Needs the whole light curve set (data/pack). Writes data/folds.parquet."""

import concurrent.futures as cf, warnings, numpy as np, pandas as pd
import candidates, confirm, fit, fold, sheet, vet, vet_all

warnings.filterwarnings("ignore")


def unseen(tic, P, T0, D, sectors):
    """brightness against time from mid-transit in the full-frame light curves of these sectors"""
    with cf.ThreadPoolExecutor(12) as ex:
        Q = [q for q in ex.map(lambda s: confirm.get(tic, int(s)), sectors) if q]
    T, Y, W = [], [], []
    for _, t, y in Q:
        ph = vet.phase(t, P, T0)
        dt = np.median(np.diff(t))
        r = vet.flat(y, win=int(round(1 / dt)) | 1, mask=np.abs(ph) < 0.75 * D)
        s = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
        ok = np.isfinite(r) & (r < 4 * s)
        T.append(ph[ok])
        Y.append(r[ok])
        W.append(np.full(ok.sum(), 1 / s**2 * dt / fold.DT))
    return map(np.concatenate, (T, Y, W))


if __name__ == "__main__":
    f, u = pd.read_parquet("data/fit.parquet"), pd.read_parquet("data/unlisted.parquet")
    S, _ = vet_all.star()
    out = []
    for x in candidates.table().itertuples():
        if x.status == candidates.STATUS[2]:
            continue
        g = f[(f.tic == x.tic) & (abs(f.P / x.period_d - 1) < 1e-3)].iloc[0]
        z = u[(u.tic == x.tic) & (abs(u.P / x.period_d - 1) < 0.01)].iloc[0]
        D = fold.DUR[int(z.d)] * fold.DT
        F, _, t0, _ = vet_all.data(x.tic)
        T, Y, W, _ = sheet.folded(F, t0, g.P, g["T0"], D)
        b = sheet.binned(T, Y, W, np.linspace(-2.25 * D, 2.25 * D, 16))
        R = float(S.RADIUS[x.tic])
        m = fit.model(b[0], g.P, g.rprs, g.b, float(np.clip(R, 0.09, 0.65)), R)
        P = round(x.period_d, 3)
        out += [(x.tic, P, "search", *v) for v in zip(b[0] * 24, b[1] * 1e6, b[2] * 1e6, m * 1e6)]
        if isinstance(z.sectors_new, str) and z.sectors_new:
            T, Y, W = unseen(x.tic, g.P, g["T0"], D, z.sectors_new.split(","))
            b = sheet.binned(T, Y, W, np.linspace(-2.25 * D, 2.25 * D, 10))
            out += [(x.tic, P, "unseen", *v, np.nan) for v in zip(b[0] * 24, b[1] * 1e6, b[2] * 1e6)]
    o = pd.DataFrame(out, columns=["tic", "P", "set", "h", "ppm", "err", "model"])
    o[["ppm", "err", "model"]] = o[["ppm", "err", "model"]].round()
    o["h"] = o.h.round(2)
    o.to_parquet("data/folds.parquet")
    print(len(o), "points,", o.tic.nunique(), "stars")
