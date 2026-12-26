"""Dates allowed by the 2-minute data, and check 4: the same transits in the raw aperture sum, without NASA's correction."""

import sys
import paths
import numpy as np, pandas as pd, pickle, glob, fold, warnings, confirm, crowded

warnings.filterwarnings("ignore")
H = paths.WORK
DT = fold.DT
s = pd.read_parquet(paths.SIGNALS)
K = pd.read_parquet(paths.READ)
K = K[K.tic.isin(s.tic)].groupby("tic").sector.apply(set)


def evidence(x):
    """the network's evidence (sectors, durations, bins), the light curve, start times and sectors, without the star's other signals"""
    z = np.load(f"{H}out/ab_{x.tic}.npz")
    A, B, F = crowded.evidence(x.tic, x.P, z["A"], z["B"], z["F"], z["t0"], z["sec"])
    return A, B, F, z["t0"], z["sec"]


def grid(x, ends):
    """periods and dates allowed by the 2-minute data, with their loss in -2 ln L"""
    A, B, _, t0, _ = evidence(x)
    A, B = A[:, x.d].astype(float), B[:, x.d].astype(float)
    D = fold.DUR[x.d] * DT
    P = x.P
    tr = t0.min()
    c0 = x.ep + np.round((t0.mean() - x.ep) / P) * P
    inn = (t0.max() + 27 - tr) / P
    far = max(abs(np.array(list(ends) + [tr, t0.max() + 27]) - c0)) / P + 10
    w = 2 * D / max(inn, 3)
    st = 0.35 * D / far
    ps = P + np.arange(-np.ceil(w / st), np.ceil(w / st) + 1) * st
    ps = ps if len(ps) < 6000 else np.linspace(P - w, P + w, 6000)
    G = []
    for p in ps:
        for e in np.arange(-3, 4) * DT:
            a, b, _, _ = fold.exact(A, B, t0, p, (c0 + e - tr) % p)
            G.append((p, c0 + e, a * abs(a) / b if b > 0 else -1e9))
    G = np.array(G)
    L = G[:, 2].max() - G[:, 2]
    k = L < 9
    return G[k], L[k], D


def series(x, unseen):
    R = []
    for f in sorted(glob.glob(f"{H}out/px_{x.tic}_{x.d}_*.pkl")):
        r = pickle.load(open(f, "rb"))
        u = r["sector"] not in K.get(x.tic, set())
        if u != unseen:
            continue
        b = r["Be"]
        a = r["e"]
        sc = max(1, 1.4826 * np.nanmedian(np.abs(a / np.sqrt(b) - np.nanmedian(a / np.sqrt(b)))))
        r["sc"] = sc
        k = crowded.busy(x.tic, x.P, r["T"])
        r["e"], r["sap"] = np.where(k, np.nan, a), np.where(k, np.nan, r["sap"])
        R.append(r)
    return R


def stack(R, col=None):
    n = np.array([len(r["T"]) for r in R])
    A = np.zeros((len(R), n.max()))
    B = A.copy()
    T = np.array([r["T"][0] for r in R])
    for i, r in enumerate(R):
        if col == "sap":
            v = r["sap"] - np.nanmedian(r["sap"])
            e = 1.4826 * np.nanmedian(np.abs(v))
            g = np.isfinite(v) & (np.abs(v) < 8 * e)
            A[i, : n[i]] = np.where(g, v / e**2, 0)
            B[i, : n[i]] = np.where(g, 1 / e**2, 0)
        else:
            a = r["e"]
            g = np.isfinite(a)
            q = r["sc"] ** 2
            A[i, : n[i]] = np.where(g, a / q, 0)
            B[i, : n[i]] = np.where(g, r["Be"] / q, 0)
    return A, B, T, n


def dip(R, G, L, P, D, col=None, seed=0, N=1000):
    A, B, T, n = stack(R, col)
    v, o = confirm.total(A, B, T, n, G[:, 0], G[:, 1], L, 0.0)
    rng = np.random.default_rng(seed)
    lo = 1.5 * D
    sh = rng.uniform(lo, P - lo, N)
    q = [confirm.total(A, B, T, n, G[:, 0], G[:, 1], L, z) for z in sh]
    z = np.array([a[0] for a in q])
    np.array([a[1][0] for a in q])
    # the dip at the best date of the 2-minute data, no freedom: unbiased depth and its true error
    j = L.argmin()
    f = confirm.total(A, B, T, n, G[j : j + 1, 0], G[j : j + 1, 1], L[j : j + 1], 0.0)[1]
    nul = np.array(
        [confirm.total(A, B, T, n, G[j : j + 1, 0], G[j : j + 1, 1], L[j : j + 1], a)[1] for a in sh]
    )
    g = nul[:, 2] > 0
    err = 1.4826 * np.median(np.abs(nul[g, 1] - np.median(nul[g, 1]))) if g.any() else np.nan
    nt = f[2] / np.median(B.max(1)[B.max(1) > 0]) if f[2] > 0 else 0
    return dict(S=o[0], dep=o[1], p=float((z >= v).mean()), dep0=f[1], err=err, nt=nt)


def one(x):
    I = series(x, False)
    G, L, D = grid(x, [])
    o = dict(tic=x.tic, P=x.P, kind=x.kind)
    i = dip(I, G, L, x.P, D)
    r = dip(I, G, L, x.P, D, "sap")
    o.update(dep=i["dep0"], dep_err=i["err"], raw_dep=r["dep0"], raw_err=r["err"])
    o["fail"] = (0.5 * i["dep0"] - r["dep0"]) / np.hypot(r["err"], 0.5 * i["err"]) > 2
    return o


if __name__ == "__main__":
    import concurrent.futures as cf

    q = s[s.kind.isin(sys.argv[1].split(","))]
    with cf.ProcessPoolExecutor(3) as ex:
        r = pd.DataFrame(list(ex.map(one, [r for _, r in q.iterrows()])))
    r.to_parquet(H + f"out/raw_{sys.argv[1]}.parquet")
    pd.set_option("display.width", 300, "display.max_columns", 60)
    c = [k for k in r if "dep" in k or "err" in k]
    r[c] = (r[c] * 1e6).round(0)
    print(r.round(3).to_string())
