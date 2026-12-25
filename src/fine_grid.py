"""The final test once more, with trial periods close enough together. Written after the test, on 2026-12-25.

The frozen search (fold.py) steps the frequency by D / (3 T) and leaves out the factor 1 / P, for the fine grid and for the
profile of each sector. A planet then drifts by up to P / 6 of its transit duration over the whole time span, P in days:
nothing at 1 day, several durations at 20 days. Here the drift never exceeds what the frozen grid allows at 3 days. Stars,
planets, networks, methods and peak finder are those of the final test.

usage: fine_grid.py run NSTARS [NPROC]    writes data/fine_grid.parquet, and goes on where it stopped
       fine_grid.py score                 compares it with the final test on the same stars"""

import os, sys, concurrent.futures as cf, numpy as np, pandas as pd
import fold, score

DT = fold.DT
P0 = 3.0  # below this period the frozen grid is fine enough
BANDS = (P0, 6.0, 12.0, 30.0)
OUT = "data/fine_grid.parquet"
METHODS = ("net", "med", "gp")


def search(A, B, t0, M, R, pmin=0.5, pmax=30.0, osf=3.0):
    """fold.search with the missing factor 1 / P above P0"""
    n = A.shape[2]
    T = max(t0.max() - t0.min() + n * DT, 20)
    res = []
    for d in range(len(fold.DUR)):
        D = fold.DUR[d] * DT
        a, b = np.ascontiguousarray(A[:, d]), np.ascontiguousarray(B[:, d])
        long = 1 / (P0 * np.exp(np.arange(0, np.log(pmax / P0), 3 * D / (osf * T))))
        parts = [(np.arange(1 / P0, 1 / pmin, D / (osf * T)), 1.0)]
        parts += [
            (long[(1 / long >= lo) & (1 / long < hi)][::-1], P0 / hi) for lo, hi in zip(BANDS, BANDS[1:])
        ]
        for f, fine in parts:
            tm = fold.tmax(1 / f, M, R)
            f = f[(D <= 1.4 * tm + DT) & (D >= 0.3 * tm)]
            if len(f) < 2:
                continue
            wx = int(np.ceil(1.5 * fold.DUR[d] / fold.STEP[d]))
            res.append((d, f, fold._scan(a, b, t0, f, int(fold.STEP[d]), fine * D / (4 * n * DT), wx)))
    return res


def stars(n):
    """the stars of the final test in a random order, so that any number of them is a fair sample"""
    t = np.sort(pd.read_parquet("data/final_net.parquet").tic.unique())
    return np.random.default_rng(5).permutation(t)[:n]


_c = {}


def one(tic, seed=2):
    """the same draw of the planet as in modal_eval.py"""
    import torch, pipeline as pl, vet_all

    torch.set_num_threads(1)
    fold.search = search
    F, X, t0, _ = vet_all.data(tic)
    R = float(vet_all.star()[0].RADIUS[tic])
    M = float(np.clip(R, 0.09, 0.65))
    rng = np.random.default_rng([seed, tic])
    P, rp = (float(np.exp(rng.uniform(np.log(a), np.log(b)))) for a, b in ((0.6, 25), (0.7, 4.0)))
    b, ep = float(rng.uniform(0, 0.85)), float(rng.uniform(0, P))
    o = []
    for w in (0, 1):
        G = pl.planet(F, t0, P, ep, rp, b, M, R)[0] if w else F
        for m in METHODS:
            A, B = {
                "net": lambda: pl.ab_net(vet_all.model("final", int(tic % 2)), G, X),
                "med": lambda: pl.ab_med(G),
                "gp": lambda: pl.ab_gp(G),
            }[m]()
            p, _ = pl.find(A, B, G, t0, M, R)
            i = dict(tic=int(tic), inj=w, method=m, P=P, rp=rp, b=b, ep=ep)
            if not len(p):
                o.append(dict(i, rank=0, S=0.0, Pf=0.0))
            o += [
                dict(i, rank=r, S=x[0], Pf=x[1], epf=x[2], d=int(x[3]), depf=x[4], nt=int(x[5]))
                for r, x in enumerate(p)
            ]
    return o


def run(n, workers=4):
    old = [pd.read_parquet(OUT)] if os.path.exists(OUT) else []
    seen = set(old[0].tic) if old else set()
    todo = [t for t in stars(n) if t not in seen]
    new = []
    with cf.ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(one, todo), 1):
            new += r
            if k % 50 == 0 or k == len(todo):
                pd.concat([*old, pd.DataFrame(new)], ignore_index=True).to_parquet(OUT)
                print(k + len(seen), flush=True)


def compare(boot=2000):
    """share of the planets found with each grid, on the same stars, thresholds set on the same stars"""
    T = pd.read_parquet("data/tce.parquet")
    new = pd.read_parquet(OUT)
    old = pd.concat([pd.read_parquet(f"data/final_{f}.parquet") for f in ("net", "classic")])
    old = old[old.tic.isin(new.tic)]
    P = new[new.inj == 1].drop_duplicates("tic").set_index("tic").P.sort_index()
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(P), (boot, len(P)))
    rows = []
    for far in (0.05, 0.01):
        hit = {}
        for g, d in (("frozen", old), ("fine", new)):
            for m, (z, s) in score.table(d.fillna({"S": 0}), T).items():
                hit[g, m] = (s.reindex(P.index) > z.quantile(1 - far)).values.astype(float)
        for m in METHODS:
            for lab, k in (("all", P > 0), ("above 10 days", P > 10)):
                a, b = hit["frozen", m] * k.values, hit["fine", m] * k.values
                q = np.quantile((b - a)[B].sum(1) / k.values[B].sum(1), [0.025, 0.975])
                rows.append((far, m, lab, int(k.sum()), a.sum() / k.sum(), b.sum() / k.sum(), *q))
        for g in ("frozen", "fine"):
            a = hit[g, "net"] - hit[g, "gp"]
            q = np.quantile(a[B].mean(1), [0.025, 0.975])
            rows.append((far, "net-gp", g, len(P), np.nan, a.mean(), *q))
    return pd.DataFrame(rows, columns="false_alarms method periods stars frozen fine low high".split())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        print(compare().round(3).to_string(index=False))
