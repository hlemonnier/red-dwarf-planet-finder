"""Injection test: one simulated planet in each of some stars, searched by every method.

A: any star. B: the fifth of the stars that vary most. C: a single transit in one sector.
usage: inject.py sample            downloads 5,000 random stars (seed 11) -> data/large/test/stars.npz
       inject.py A net,med12h,med3d,gp 1000 [nproc]   -> data/large/test/A_net,med12h,med3d,gp.parquet"""

import os, sys, time, warnings

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
import paths
import concurrent.futures as cf, numpy as np, pandas as pd, requests, torch
import fold2, gp, grid, lcfast, pipeline, stages

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
gp.DUR = fold2.DUR
TEST = paths.DATA + "test/"
os.makedirs(TEST, exist_ok=True)
_c = {}


def get():
    if not _c:
        z = np.load(TEST + "stars.npz")
        M = pd.read_parquet(TEST + "stars.parquet")
        T = pd.read_parquet(paths.STARS).set_index("tic")
        _c.update(F=z["F"], X=z["X"], M=M, T=T, g=M.groupby("tic").indices)
    return _c


def activity(F0):
    F0 = np.asarray(F0, float)[:, :4194]
    d = F0[:, 2:] - 2 * F0[:, 1:-1] + F0[:, :-2]
    s = 1.4826 * np.nanmedian(np.abs(d), 1) / 6**0.5
    g = F0.reshape(len(F0), -1, 18)
    m = np.where(np.isfinite(g).sum(2) >= 9, np.nanmean(g, 2), np.nan)
    q = np.nanpercentile(m, [5, 95], axis=1)
    return (q[1] - q[0]) / 2 / (1.645 * s / 18**0.5)


def coef(method, F, X, fold):
    f = torch.tensor(F)
    if method == "net":
        if ("m", fold) not in _c:
            _c["m", fold] = stages.network(paths.NETWORK.format(1 - fold))
        o = [
            stages.ab(_c["m", fold], f[j : j + 8].float(), torch.tensor(X[j : j + 8]), False)
            for j in range(0, len(F), 8)
        ]
        a, b, s = (torch.cat([x[k] for x in o]) for k in range(3))
        s = s[:, None, None]
        return (a / s).numpy(), (b / s**2).numpy()
    if method in ("med12h", "med3d"):
        a, b, s = stages.matched(f.float(), 73 if method == "med12h" else 433)
        k = stages.mask(f[:, 0].float())
        s = s[..., None]
        return (a / s).masked_fill(k, 0).nan_to_num(0, 0, 0).numpy().astype(np.float32), (
            b / s**2
        ).masked_fill(k, 0).nan_to_num(0, 0, 0).numpy().astype(np.float32)
    A, B = [], []
    for x in F:
        try:
            a, b = gp.fit(x[0].astype(float))[:2]
        except Exception:
            a = b = np.zeros((len(fold2.DUR), F.shape[2]), np.float32)
        A.append(a)
        B.append(b)
    k = stages.mask(f[:, 0].float()).numpy()
    A, B = np.nan_to_num(np.stack(A)), np.nan_to_num(np.stack(B))
    A[k] = 0
    B[k] = 0
    return A.astype(np.float32), B.astype(np.float32)


def star(a):
    tic, methods, kind = a
    c = get()
    i = c["g"][tic]
    i = i[np.argsort(c["M"].t0.values[i])]
    q = c["T"].loc[tic]
    R = float(q.RADIUS)
    Ms = grid.mass(q.RADIUS, q.TEFF, q.LOGG)
    rng = np.random.default_rng([2, tic])
    out = []
    if kind == "C":
        i = i[[rng.integers(len(i))]]
    F = c["F"][i].astype(np.float32)
    X = c["X"][i]
    t0 = c["M"].t0.values[i].astype(float)
    inf = dict(tic=tic, ns=len(i), R=R, act=float(np.median(activity(F[:, 0]))))
    ok = np.isfinite(F[:, 0])
    for w in (0, 1):
        G = F
        if w:
            for _ in range(400):
                b = float(rng.uniform(0, 0.9))
                if kind == "C":
                    P = float(np.exp(rng.uniform(np.log(30), np.log(500))))
                    rp = float(np.exp(rng.uniform(np.log(2), np.log(10))))
                    ep = float(rng.uniform(0.3, 28.5))
                else:
                    P = float(np.exp(rng.uniform(np.log(0.5), np.log(30))))
                    rp = float(np.exp(rng.uniform(np.log(1), np.log(8))))
                    ep = float(rng.uniform(0, P))
                n = 0
                for s in range(len(i)):
                    k = np.arange(
                        np.ceil((t0[s] - t0.min() - ep) / P), np.floor((t0[s] - t0.min() + 29.1 - ep) / P) + 1
                    )
                    j = np.round((ep + k * P - t0[s] + t0.min()) / fold2.DT).astype(int)
                    j = j[(j > 2) & (j < 4197)]
                    n += int(sum(ok[s, y - 2 : y + 3].all() for y in j))
                if n >= (1 if kind == "C" else 3):
                    break
            else:
                return out
            G, dep = pipeline.planet(F, t0, P, ep, rp, b, Ms, R, (0.35, 0.22))
            G = G.astype(np.float32)
            inf.update(P=P, rp=rp, b=b, ep=ep, dep=dep, n=n)
        for m in methods:
            t = time.time()
            A, B = coef(m, G, X, tic % 2)
            t1 = time.time()
            if kind == "C":
                ev = fold2.singles(A, B)
                for r, (s, k, d, z, de) in enumerate(ev):
                    out.append(dict(inf, inj=w, method=m, rank=r, S=z, tf=k * fold2.DT, d=d, depf=de))
                continue
            p, ev, _ = fold2.find(A, B, t0, Ms, R, thr=5.0)
            for r, x in enumerate(p if len(p) else [None]):
                out.append(
                    dict(
                        inf,
                        inj=w,
                        method=m,
                        rank=r,
                        tab=t1 - t,
                        tse=time.time() - t1,
                        **(
                            dict(S=0.0, Pf=0.0)
                            if x is None
                            else dict(
                                S=x[0],
                                Pf=x[1],
                                epf=x[2],
                                d=int(x[3]),
                                depf=x[4],
                                nt=x[5],
                                share=x[6],
                                rm=x[7],
                                Sl=x[8],
                                chi=x[9],
                            )
                        ),
                    )
                )
    return out


def sample(n=5000, seed=11):
    """light curves of random Sun-like stars"""
    T = pd.read_parquet(paths.STARS)
    L = pd.read_parquet(paths.LIGHT_CURVES)
    L = L[L.tic.isin(np.random.default_rng(seed).choice(T.tic[~T.dwarf].values, n, replace=False))]
    S = requests.Session()
    S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=5))

    def one(k):
        try:
            o = lcfast.grid(S.get(stages.B + k, timeout=60).content)
            return None if o is None else (*lcfast.split(o[0]), o[1])
        except Exception as e:
            print(k, repr(e))

    with cf.ThreadPoolExecutor(24) as ex:
        R = list(ex.map(one, L.key))
    g = [i for i, r in enumerate(R) if r is not None]
    M = L.iloc[g][["tic", "sector"]].reset_index(drop=True)
    M = pd.concat([M, pd.DataFrame([R[i][2] for i in g])], axis=1)
    np.savez(
        TEST + "stars.npz",
        F=np.array([R[i][0] for i in g], np.float32),
        X=np.array([R[i][1] for i in g], np.float16),
    )
    M.to_parquet(TEST + "stars.parquet")
    print(len(M), "light curves of", M.tic.nunique(), "stars")


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample()
        sys.exit()
    kind, methods, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
    c = get()
    tics = np.array(sorted(c["g"]))
    p = np.random.default_rng(3).permutation(len(tics))
    if kind == "B":
        a = np.concatenate([activity(c["F"][j : j + 500, 0]) for j in range(0, len(c["F"]), 500)])
        a = c["M"].assign(act=a).groupby("tic").act.median().reindex(tics).values
        tics = tics[p]
        a = a[p]
        tics = tics[a > np.nanquantile(a, 0.8)]
    else:
        tics = tics[p] if kind == "A" else tics[p[::-1]]
    J = [(int(t), methods, kind) for t in tics[:n]]
    t = time.time()
    with cf.ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as ex:
        r = [y for x in ex.map(star, J, chunksize=4) for y in x]
    pd.DataFrame(r).to_parquet(f"{TEST}{kind}_{sys.argv[2]}.parquet")
    print(kind, methods, len(J), "stars", round(time.time() - t), "s")
