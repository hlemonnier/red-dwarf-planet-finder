"""Checks 6, 7 and 8: transit by transit, halves, thruster firings, gaps, sky, odd and even transits, second dip."""

import paths  # noqa: F401, sets the import path
import timing, numpy as np, pandas as pd, fold, pickle, glob
from scipy.stats import chi2

DT = fold.DT
H = timing.H


def one(x):
    z = np.load(f"{H}out/ab_{x.tic}.npz")
    A, B, F, X, t0, sec = z["A"].astype(float), z["B"].astype(float), z["F"], z["X"], z["t0"], z["sec"]
    D = fold.DUR[x.d] * DT
    e = fold.events(A, B, t0, x.d, x.P, (x.ep - t0.min()) % x.P)
    fire = {}
    for f in glob.glob(f"{H}out/px_{x.tic}_{x.d}_*.pkl"):
        r = pickle.load(open(f, "rb"))
        fire[r["sector"]] = r["fire"]
    a, b = e[:, 3], e[:, 4]
    dep = a.sum() / b.sum()
    S = a.sum() / np.sqrt(b.sum())
    c2 = ((a - dep * b) ** 2 / b).sum()
    n = len(a)
    t = np.array([t0[int(q[0])] + q[2] * DT for q in e])
    drop = np.zeros(n, bool)
    why = []
    for i, q in enumerate(e):
        s, k = int(q[0]), int(q[2])
        ok = np.isfinite(F[s, 0])
        idx = np.where(ok)[0]
        g = np.concatenate([[idx[0]], idx[1:][np.diff(idx) > 24], idx[:-1][np.diff(idx) > 24], [idx[-1]]])
        w = ""
        if np.abs(g - k).min() * DT < 0.5:
            w += "gap "
        fr = fire.get(int(sec[s]), np.array([]))
        if len(fr) and np.abs(fr - t[i]).min() < D:
            w += "fire "
        bk = X[s, 0]
        h = fold.DUR[x.d] // 2
        near = bk[max(0, k - h) : k + h + 1]
        far = np.r_[bk[max(0, k - 6 * h - 6) : max(0, k - 2 * h - 2)], bk[k + 2 * h + 2 : k + 6 * h + 6]]
        if np.isfinite(near).any() and np.isfinite(far).sum() > 5:
            sd = 1.4826 * np.nanmedian(np.abs(far - np.nanmedian(far))) + 0.05
            if (np.nanmean(near) - np.nanmedian(far)) / sd > 5 and np.nanmean(near) - np.nanmedian(far) > 0.5:
                w += "sky "
        drop[i] = bool(w)
        why.append(w)
    k = ~drop
    Sc = a[k].sum() / np.sqrt(b[k].sum()) if k.any() else 0
    ex = S * np.sqrt(b[k].sum() / b.sum()) if k.any() else 0
    o = np.argsort(t)
    hb = np.cumsum(b[o]) / b.sum()
    h1 = o[hb <= 0.5] if (hb <= 0.5).any() else o[:1]
    h2 = np.setdiff1d(o, h1)
    f = lambda i: (a[i].sum() / b[i].sum(), 1 / np.sqrt(b[i].sum()))
    d1, d2 = f(h1), f(h2)
    return dict(
        tic=x.tic,
        P=x.P,
        kind=x.kind,
        n=n,
        S=S,
        big=a.max() / a.sum(),
        chi_p=chi2.sf(c2, n - 1),
        half1=d1[0] * 1e6,
        half2=d2[0] * 1e6,
        half_sig=abs(d1[0] - d2[0]) / np.hypot(d1[1], d2[1]),
        dropped=int(drop.sum()),
        S_clean=Sc,
        S_want=ex,
        ratio=Sc / ex if ex else np.nan,
        why=";".join(sorted(set(" ".join(why).split()))),
    )


if __name__ == "__main__":
    r = pd.DataFrame([one(x) for _, x in timing.s.iterrows()])
    r["fail"] = (
        np.where((r.n >= 5) & (r.big > 0.5), "big ", "")
        + np.where(r.chi_p < 0.01, "scatter ", "")
        + np.where(r.half_sig > 3, "halves ", "")
        + np.where((r.ratio < 0.75), "instrument ", "")
    )
    p2 = pd.read_parquet("data/pass2.parquet")[
        ["tic", "P", "oe_sig", "sec_S", "neg_S", "rot", "Prot", "Arot", "T14", "Tmax"]
    ]
    r = r.merge(p2, on=["tic", "P"], how="left")
    r["fail"] += np.where(r.oe_sig > 3, "odd-even ", "") + np.where(r.sec_S > 4, "second dip ", "")
    r.to_parquet(H + "out/single_transits.parquet")
    pd.set_option("display.width", 260, "display.max_columns", 60)
    print(
        r.sort_values(["kind", "S"])
        .round(
            {
                "P": 3,
                "S": 1,
                "big": 2,
                "chi_p": 3,
                "half1": 0,
                "half2": 0,
                "half_sig": 1,
                "S_clean": 1,
                "S_want": 1,
                "ratio": 2,
                "oe_sig": 1,
                "sec_S": 1,
                "neg_S": 1,
                "rot": 3,
                "Prot": 2,
                "Arot": 4,
                "T14": 1,
                "Tmax": 1,
            }
        )
        .to_string()
    )
