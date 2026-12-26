"""Check 3: the predicted dates in sectors that the search never read, with the light curves of photometry.py."""

import paths  # noqa: F401, sets the import path
import timing, pickle, glob, numpy as np, pandas as pd, sys, fold, confirm, crowded

H = timing.H


def load(x, un):
    """own photometry of the sectors never read (un) or read, without the transits of the star's other signals"""
    R = [
        r
        for f in sorted(glob.glob(f"{H}out/ph_{x.tic}_{x.d}_*.pkl"))
        for r in [pickle.load(open(f, "rb"))]
        if "bad" not in r and (r["sector"] not in timing.K.get(x.tic, set())) == un
    ]
    for r in R if x.tic in crowded.STARS else []:
        k = crowded.busy(x.tic, x.P, r["T"])
        r["A"], r["B"] = np.where(k, 0, r["A"]), np.where(k, 0, r["B"])
        k = crowded.busy(x.tic, x.P, r["time"])
        r["time"], r["flux"] = r["time"][~k], r["flux"][~k]
    return R


def st(R):
    n = np.array([len(r["T"]) for r in R])
    A = np.zeros((len(R), n.max()))
    B = A.copy()
    for i, r in enumerate(R):
        A[i, : n[i]], B[i, : n[i]] = r["A"], r["B"]
    return A, B, np.array([r["T"][0] for r in R]), n


def test(R, G, L, P, D, N=2000, seed=0):
    A, B, T, n = st(R)
    f = lambda z: confirm.total(A, B, T, n, G[:, 0], G[:, 1], L, z)
    v, o = f(0.0)
    rng = np.random.default_rng(seed)
    sh = rng.uniform(1.5 * D, P - 1.5 * D, N)
    q = [f(z) for z in sh]
    z = np.array([a[0] for a in q])
    j = L.argmin()
    g = lambda z: confirm.total(A, B, T, n, G[j : j + 1, 0], G[j : j + 1, 1], L[j : j + 1], z)[1]
    o0 = g(0.0)
    nul = np.array([g(z) for z in sh])
    k = nul[:, 2] > 0
    err = 1.4826 * np.median(np.abs(nul[k, 1] - np.median(nul[k, 1])))
    return dict(
        S=o[0],
        p=float((z >= v).mean()),
        dep=o[1],
        dep0=o0[1],
        err=max(err, 1 / np.sqrt(o0[2]) if o0[2] > 0 else 9),
        info=o0[2],
    )


def count(R, P, ep):
    c = 0
    for r in R:
        for k in range(int(np.ceil((r["T"][0] - ep) / P)), int(np.floor((r["T"][-1] - ep) / P)) + 1):
            i = int(round((ep + k * P - r["T"][0]) / fold.DT))
            c += i < len(r["T"]) and r["B"][i] > 0
    return c


def one(x):
    U, I = load(x, True), load(x, False)
    G, L, D = timing.grid(x, [r["T"][0] for r in U])
    i = test(I, G, L, x.P, D)
    o = dict(tic=x.tic, P=x.P, kind=x.kind, score=x.score, in_S=i["S"], in_dep=i["dep0"], in_err=i["err"])
    if U:
        u = test(U, G, L, x.P, D)
        j = L.argmin()
        o.update(
            un_n=count(U, G[j, 0], G[j, 1]),
            un_S=u["S"],
            un_p=u["p"],
            un_exp=i["dep0"] / u["err"],
            un_dep=u["dep0"],
            un_err=u["err"],
            diff=(u["dep0"] - i["dep0"]) / np.hypot(u["err"], i["err"]),
            sec=",".join(str(r["sector"]) for r in U),
        )
    return o


if __name__ == "__main__":
    import concurrent.futures as cf

    q = timing.s[timing.s.kind.isin(sys.argv[1].split(","))]
    with cf.ProcessPoolExecutor(4) as ex:
        r = pd.DataFrame(list(ex.map(one, [a for _, a in q.iterrows()])))
    r.to_parquet(H + f"out/unseen_{sys.argv[1]}.parquet")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    for c in ("in_dep", "in_err", "un_dep", "un_err"):
        r[c] *= 1e6
    print(
        r.round(
            {
                "P": 3,
                "score": 1,
                "in_S": 1,
                "in_dep": 0,
                "in_err": 0,
                "un_S": 1,
                "un_p": 4,
                "un_exp": 1,
                "un_dep": 0,
                "un_err": 0,
                "diff": 1,
            }
        ).to_string()
    )
