"""check 5: which star makes the dip. All sectors at once; the noise is the same fit at wrong phases."""

import paths  # noqa: F401, sets the import path
import timing, transits, numpy as np, pandas as pd, pickle, glob, sys, fold, warnings, crowded

warnings.filterwarnings("ignore")
DT = fold.DT
H = timing.H


def one(x, N=600):
    _, P, ep, D = transits.table(x)
    R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{H}out/px_{x.tic}_{x.d}_*.pkl"))]
    want = 1.5e4 * 10 ** (-0.4 * (R[0]["mag"][0] - 10))
    R = [r for r in R if want / 2 < r["F0"] < 2 * want]
    info = {}
    for r in R:
        for s, m, q in zip(r["src"], r["mag"], r["sep"]):
            info.setdefault(s, (m, q))
    t0 = R[0]["src"][0]
    d0_ = transits.table(x)[0]
    x0 = max((d0_.ppm / d0_.err**2).sum() / (1 / d0_.err**2).sum(), 50) * 1e-6
    ids = [t0] + [
        s
        for s in info
        if s != t0 and x0 * 10 ** (0.4 * (info[s][0] - info[t0][0])) < 1.6 and info[s][1] < 210
    ]
    ids = ids[:1] + sorted(ids[1:], key=lambda s: info[s][0] + (0 if info[s][1] > 40 else -9))[:450]
    ix = {s: i for i, s in enumerate(ids)}
    n = len(ids)
    rng = np.random.default_rng(1)
    sh = np.concatenate([[0], rng.uniform(1.5 * D, P - 1.5 * D, N)])
    A = np.zeros((N + 1, n))
    B = np.zeros((N + 1, n, n))
    ne = 0
    for r in R:
        u = np.array([s in ix for s in r["src"]])
        k = np.array([ix[s] for s in r["src"][u]])
        a = r["a"].astype(float)[:, u]
        a[crowded.busy(x.tic, x.P, r["T"])] = np.nan
        r["B"] = r["B"][np.ix_(u, u)]
        z = a[:, 0] / np.sqrt(r["B"][0, 0])
        sc = max(1, 1.4826 * np.nanmedian(np.abs(z - np.nanmedian(z))))
        ok = np.isfinite(a[:, 0]) & (np.abs(z) < max(8 * sc, 2.5 * x0 * np.sqrt(r["B"][0, 0])))
        for j, q in enumerate(sh):
            c = np.arange(np.ceil((r["T"][0] - ep - q) / P), np.floor((r["T"][-1] - ep - q) / P) + 1)
            i = np.round((ep + q + c * P - r["T"][0]) / DT).astype(int)
            i = i[(i >= 0) & (i < len(ok))]
            i = i[ok[i]]
            if len(i):
                A[j, k] += a[i].sum(0) / sc**2
                B[j][np.ix_(k, k)] += len(i) * r["B"] / sc**2
            if j == 0:
                ne += len(i)
    b = np.einsum("jii->ji", B)
    dep = A / np.where(b > 0, b, np.inf)
    chi = np.where(A > 0, A**2 / np.where(b > 0, b, np.inf), 0)
    chi = np.where(A > b, 2 * A - b, chi)
    o = []
    _d0, dn = dep[0], dep[1:]
    sd = 1.4826 * np.median(np.abs(dn - np.median(dn, 0)), 0)
    for i in range(1, n):
        m, s = info[ids[i]]
        if b[0, i] <= 0:
            continue
        need = dep[0, 0] * 10 ** (0.4 * (m - info[ids[0]][0]))  # eclipse depth this star would need
        obs = chi[0, 0] - chi[0, i]
        f = []
        for src in (
            0,
            i,
        ):  # the same dip put on the target, then on the neighbour, over the noise of the wrong phases
            An = A[1:] + min(dep[0, src], 1) * B[1:, :, src]
            bn = b[1:]
            g = bn[:, 0] > 0.3 * b[0, 0]
            q = np.where(An > bn, 2 * An - bn, An**2 / np.where(bn > 0, bn, np.inf) * (An > 0))
            f.append((q[g, 0] - q[g, i]))
        zt = (obs - np.median(f[0])) / (1.4826 * np.median(np.abs(f[0] - np.median(f[0]))) + 1e-9)
        zi = (obs - np.median(f[1])) / (1.4826 * np.median(np.abs(f[1] - np.median(f[1]))) + 1e-9)
        o.append((ids[i], m, s, need, dep[0, i], obs, zt, zi))
    o = pd.DataFrame(o, columns="gaia T sep need fit dchi z_target z_star".split())
    cap = o[(o.need < 1.5) & (o.sep < 205)].sort_values("sep")
    return dict(
        tic=x.tic,
        P=x.P,
        kind=x.kind,
        ne=ne,
        dep=dep[0, 0] * 1e6,
        sd=sd[0] * 1e6,
        near=cap.sep.min() if len(cap) else np.nan,
        ncap=len(cap),
        worst=cap.z_star.min() if len(cap) else np.nan,
        worst10=cap[cap.sep > 10].z_star.min() if len(cap) else np.nan,
        zt=cap.sort_values("dchi").z_target.iloc[0] if len(cap) else np.nan,
        mindchi=cap.dchi.min() if len(cap) else np.nan,
    ), cap


if __name__ == "__main__":
    import concurrent.futures as cf

    q = [a for _, a in timing.s[timing.s.kind.isin(sys.argv[1].split(","))].iterrows()]
    with cf.ProcessPoolExecutor(4) as ex:
        r = list(ex.map(one, q))
    pd.set_option("display.width", 220)
    d = pd.DataFrame([a for a, _ in r])
    d.to_parquet(H + f"out/star_{sys.argv[1]}.parquet")
    print(
        d.round(
            {"P": 3, "dep": 0, "sd": 0, "near": 1, "worst": 1, "worst10": 1, "zt": 1, "mindchi": 1}
        ).to_string()
    )
    pickle.dump(
        {paths.name(a["tic"], a["P"]): c for a, c in r}, open(H + f"out/star_{sys.argv[1]}.pkl", "wb")
    )
    if sys.argv[1] == paths.NEW:
        for a, c in r:
            print(a["tic"])
            print(
                c.sort_values("z_star")
                .head(5)
                .round({"T": 1, "sep": 1, "need": 3, "fit": 3, "dchi": 1, "z_target": 1, "z_star": 1})
                .to_string(index=False)
            )
