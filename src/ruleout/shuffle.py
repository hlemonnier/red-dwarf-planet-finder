"""Check 10: the star's own evidence cut in half-day blocks, shuffled inside each sector, and searched again like the real one.

usage: shuffle.py 1000 TIC,TIC   for every new signal of these stars"""

import os, sys

os.environ["NUMBA_NUM_THREADS"] = "1"
import paths
import numpy as np, pandas as pd, pipeline as pl, stars, time, timing, concurrent.futures as cf

H = paths.WORK
L = 72
s = pd.read_parquet(paths.SIGNALS)


def run(a):
    x, i0, n = a
    tic = x.tic
    A, B, F, t0, _ = timing.evidence(x)
    R, M = float(x.RADIUS), stars.mass(x)
    N = A.shape[2]
    o = []
    for j in range(i0, i0 + n):
        g = np.random.default_rng([int(tic), j + 1, 5])
        a_, b_ = A.copy(), B.copy()
        f = F.copy()
        if j >= 0:
            for q in range(len(A)):
                bl = [np.arange(k, min(k + L, N)) for k in range(0, N, L)]
                p = np.concatenate([bl[k] for k in g.permutation(len(bl))])
                a_[q] = A[q][:, p]
                b_[q] = B[q][:, p]
                f[q] = F[q][..., p]
        r = pl.find(a_, b_, f, t0, M, R)[0]
        o.append((tic, j, r[0, 0] if len(r) else 0, r[0, 1] if len(r) else 0))
    return o


if __name__ == "__main__":
    T = [int(t) for t in sys.argv[2].split(",")]
    n = int(sys.argv[1])
    if n < 1:
        raise SystemExit("The number of shuffles must be positive.")
    for _, x in s[s.tic.isin(T) & (s.kind == paths.NEW)].iterrows():
        t = paths.name(x.tic, x.P)
        a = time.time()
        r = run((x, -1, 1))
        dt = time.time() - a
        print(t, "real", r[0][2:], "%.1f s" % dt, flush=True)
        J = [(x, i, min(5, n - i)) for i in range(0, n, 5)]
        with cf.ProcessPoolExecutor(4) as ex:
            q = [x for y in ex.map(run, J) for x in y]
        d = pd.DataFrame(q, columns="tic j S P".split())
        d.to_parquet(H + f"out/shuf_{t}.parquet")
        print(
            t,
            "n",
            len(d),
            "best",
            d.S.max().round(2),
            "p",
            (d.S >= r[0][2]).mean(),
            "95%%: %.2f" % d.S.quantile(0.95),
            "%.0f s" % (time.time() - a),
            flush=True,
        )
