"""Score the injection test and the known planets. Rules fixed in plan.md, except the date: a full transit duration is allowed here,
half of it in the plan. With half, the network loses 0.1 point at 5% false alarms and the two others nothing."""

import sys, numpy as np, pandas as pd

W = np.array([4, 6, 9, 12, 18, 27]) * 10 / 1440.0


def match(d):
    r = d.Pf / d.P
    ok = np.zeros(len(d), bool)
    for m in (0.5, 1, 2):
        ok |= np.abs(r / m - 1) < 0.005
    w = np.maximum(W[d.d.fillna(0).astype(int)], 0.04)
    ph = ((d.epf - d.ep + d.P / 2) % d.P - d.P / 2).abs()
    ph2 = ((d.epf - d.ep + d.P / 4) % (d.P / 2) - d.P / 4).abs()
    return ok & ((ph < w) | ((np.abs(r - 0.5) < 0.0025) & (ph2 < w)))


def real(d, T):
    g = {t: x.P.values for t, x in T[T.toi.notna() | (T.eb == "true")].groupby("tic")}
    return np.array(
        [
            any(abs(q / (p * m) - 1) < 0.005 for q in g.get(t, ()) for m in (0.5, 1, 2))
            for t, p in zip(d.tic, d.Pf)
        ]
    )


def table(d, T, clean=True):
    """per method: best score of each star without injection, and best score of a peak that matches the injected planet"""
    o = {}
    for m, g in d.groupby("method"):
        z = g[g.inj == 0]
        if clean:
            z = z[~z.tic.isin(z[real(z, T) & (z.S > 6)].tic)]
        j = g[g.inj == 1]
        o[m] = (
            z.groupby("tic").S.max(),
            j[match(j)].groupby("tic").S.max().reindex(sorted(j.tic.unique())).fillna(0),
        )
    return o


def limits(far=0.05):
    """score that a share far of the control stars of the final test exceed, for each method"""
    d = pd.concat([pd.read_parquet(f"data/final_{f}.parquet") for f in ("net", "classic")]).fillna({"S": 0})
    o = table(d, pd.read_parquet("data/tce.parquet"))
    return {m: n.quantile(1 - far) for m, (n, _) in o.items()}


def rates(o, far, boot=0, seed=0):
    r = {m: (s > n.quantile(1 - far)).mean() for m, (n, s) in o.items()}
    if not boot:
        return r
    rng = np.random.default_rng(seed)
    B = []
    tic = sorted(set.intersection(*[set(s.index) for _, s in o.values()]))
    N = {m: n.reindex(tic).values for m, (n, s) in o.items()}
    S = {m: s.reindex(tic).values for m, (n, s) in o.items()}
    for _ in range(boot):
        i = rng.integers(0, len(tic), len(tic))
        B.append({m: (S[m][i] > np.nanquantile(N[m][i], 1 - far)).mean() for m in o})
    return r, pd.DataFrame(B)


if __name__ == "__main__":
    T = pd.read_parquet("data/tce.parquet")
    d = pd.concat([pd.read_parquet(f) for f in sys.argv[1:]])
    print("errors", (d.inj == -1).sum())
    d = d[d.inj >= 0].copy()
    d["S"] = d.S.fillna(0)
    c = set.intersection(*[set(g.tic) for _, g in d.groupby("method")])
    d = d[d.tic.isin(c)]
    print("stars", len(c))
    for cl in (True, False):
        o = table(d, T, cl)
        for far in (0.05, 0.02, 0.01):
            r, B = rates(o, far, 1000)
            print(
                "control cleaned" if cl else "control raw",
                f"FAR {far:.0%}",
                {m: f"{v:.3f} (thr {o[m][0].quantile(1 - far):.2f})" for m, v in r.items()},
                {
                    f"net-{m}": (round(r["net"] - r[m], 3), *(B.net - B[m]).quantile([0.025, 0.975]).round(3))
                    for m in r
                    if m != "net"
                }
                if "net" in r
                else "",
            )
    A = pd.concat([pd.read_parquet(f"data/act{f}.parquet") for f in (0, 1)]).groupby("tic").act.median()
    o = table(d, T)
    info = d[d.inj == 1].drop_duplicates("tic").set_index("tic")
    a = A.reindex(info.index)
    q = pd.qcut(a, 3, labels=["quiet", "medium", "active"])
    print(a.groupby(q, observed=True).agg(["min", "max"]).round(2).to_string())
    for far in (0.05, 0.01):
        t = {m: n.quantile(1 - far) for m, (n, s) in o.items()}
        h = pd.DataFrame({m: s > t[m] for m, (n, s) in o.items()})
        print(f"\nrecovered at {far:.0%}")
        print(h.groupby(q.reindex(h.index), observed=True).mean().round(3).to_string())
        print(
            h.groupby(pd.cut(info.rp.reindex(h.index), [0.7, 1, 1.4, 2, 2.8, 4])).mean().round(3).to_string()
        )
        print(h.groupby(pd.cut(info.P.reindex(h.index), [0.6, 1.5, 4, 10, 25])).mean().round(3).to_string())
        # threshold set inside each activity class
        print(
            "own threshold per class",
            {
                str(k): {
                    m: round((s.reindex(i) > n.reindex(i).quantile(1 - far)).mean(), 3)
                    for m, (n, s) in o.items()
                }
                for k, i in q.groupby(q, observed=True).groups.items()
            },
        )
