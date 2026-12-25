"""Automatic vetting of every signal of the blind search above a threshold. usage: vet_all.py peaks.parquet threshold model_tag out.parquet [gp] [scr] [all]
gp: also measure the signal with the Gaussian process; scr: the light curves are shuffled as in scramble.py; all: every peak of a
star, not only the first."""

import sys, warnings, numpy as np, pandas as pd, concurrent.futures as cf, traceback

warnings.filterwarnings("ignore")
import torch, pipeline as pl, fold, vet, scramble

torch.set_num_threads(1)
_c = {}


def data(tic):
    fd = int(tic % 2)
    if fd not in _c:
        M = pd.read_parquet(f"data/pack/M{fd}.parquet")
        _c[fd] = (
            M,
            M.groupby("tic").indices,
            np.load(f"data/pack/F{fd}.npy", mmap_mode="r"),
            np.load(f"data/pack/X{fd}.npy", mmap_mode="r"),
        )
    M, g, F, X = _c[fd]
    i = np.sort(g[tic])
    return (
        np.array(F[i], np.float32),
        np.array(X[i]).astype(np.float32),
        M.t0.values[i].astype(float),
        M.sector.values[i],
    )


def clock(tic):
    """true time of every bin: the grid counts the cadences of the satellite, which moves towards the star or away from it"""
    M, g = _c[int(tic % 2)][:2]
    m = M.iloc[np.sort(g[tic])]
    i = np.arange(4200)
    return np.stack([a + b * i + c * i**2 + d * i**3 for a, b, c, d in zip(m.t0, m.c1, m.c2, m.c3)])


def model(tag, fd):
    if (tag, fd) not in _c:
        _c[tag, fd] = pl.load_net(f"data/models/{tag}_{1 - fd}.pt")
    return _c[tag, fd]


def star():
    if "S" not in _c:
        _c["S"] = pd.read_parquet("data/targets.parquet").set_index("tic")
        _c["T"] = pd.read_parquet("data/tce.parquet")
    return _c["S"], _c["T"]


def one(a):
    tic, P, ep, d, tag, usegp, scr = a
    try:
        S, T = star()
        F, X, t0, sec = data(tic)
        R = float(S.RADIUS[tic])
        Ms = float(np.clip(R, 0.09, 0.65))
        r = dict(tic=tic, P=P, ep=ep, d=d)
        tr = t0.min()
        o = scramble.order(tic, len(F), F.shape[2]) if scr else None
        mix = (lambda A, B: (scramble.apply(A, o), scramble.apply(B, o))) if scr else (lambda A, B: (A, B))
        A, B = mix(*pl.clean(*pl.ab_net(model(tag, int(tic % 2)), F, X), F))
        q = vet.check(A, B, F, X, t0, sec, P, ep, d, Ms, R, scramble.times(t0, o, fold.DT) if scr else None)
        if q is None:
            return r
        r.update({k: v for k, v in q.items() if k != "sect"})
        r["sectors"] = ",".join(f"{s}:{v * 1e6:.0f}+-{w * 1e6:.0f}" for s, v, w in q["sect"])
        for n, f in (("med", lambda: pl.ab_med(F)),) + ((("gp", lambda: pl.ab_gp(F)),) if usegp else ()):
            A, B = mix(*pl.clean(*f(), F))
            best = 0
            for j in range(max(0, d - 1), min(6, d + 2)):
                for e in (ep - tr) + np.arange(-3, 4) * fold.DT:
                    a_, b_, nt, mx = fold.exact(A[:, j], B[:, j], t0, P, e % P)
                    best = max(best, a_ / np.sqrt(b_) if b_ > 0 else 0)
            r["S_" + n] = best
        r.update(vet.nasa(T, tic, P, ep, 0))
        return r
    except Exception:
        return dict(tic=tic, P=P, err=traceback.format_exc()[-400:])


if __name__ == "__main__":
    pk, thr, tag, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    p = pd.read_parquet(pk)
    p = p[(p.S >= thr) & (p["rank"] >= 0)].sort_values("S", ascending=False)
    if "Pf" in p:
        tr = pd.concat([pd.read_parquet(f"data/pack/M{f}.parquet") for f in (0, 1)]).groupby("tic").t0.min()
        p["P"] = p.Pf
        p["ep"] = p.epf + p.tic.map(tr)
    p = p.drop_duplicates("tic") if "all" not in sys.argv else p
    J = [
        (int(t), float(P), float(e), int(d), tag, "gp" in sys.argv, "scr" in sys.argv)
        for t, P, e, d in zip(p.tic, p.P, p.ep, p.d)
    ]
    print(len(J), "signals", flush=True)
    with cf.ProcessPoolExecutor(4) as ex:
        r = list(ex.map(one, J, chunksize=4))
    o = pd.DataFrame(r).merge(
        p[["tic", "P", "S", "rm", "nsec", "share", "Sl"]].rename(columns=dict(S="score", nsec="nsec_")),
        on=["tic", "P"],
        how="left",
    )
    o.to_parquet(out)
    print("errors", o.err.notna().sum() if "err" in o else 0)
