"""Check 10 around Sun-like stars: the star's own evidence cut in half-day blocks, shuffled inside each sector, and searched again.

The same rule for every signal: 1,000 shuffles without an early stop, and the signals that the search had removed before this one are
removed here too. Two versions: "kept" leaves the signal's own transits in the shuffled data, as shuffle.py did for the red dwarfs;
"removed" takes them out first, which is the rule of the plan of this search (at most one shuffle in 1,000 may do as well).

usage: shuffle.py [number of shuffles] [processes]  -> data/large/shuffles/, results/large/shuffles.csv"""

import hashlib, os, sys, time

os.environ["NUMBA_NUM_THREADS"] = "1"
import paths
import concurrent.futures as cf, numpy as np, pandas as pd, fold2, grid

BLOCK = 72  # ten-minute bins: half a day
OUT = paths.DATA + "shuffles/"


def evidence(x, table):
    # A full survey has its own evidence directory. A checkout can rebuild
    # the follow-up stars alone with SEARCH=large python src/ruleout/network.py.
    path = f"{paths.DATA}evidence/ab_{x.tic}.npz"
    if not os.path.isfile(path):
        path = f"{paths.DATA}ruleout/out/ab_{x.tic}.npz"
    z = np.load(path)
    A, B, t0 = z["A"].copy(), z["B"].copy(), z["t0"]
    for p in str(x.removed_first).split() if isinstance(x.removed_first, str) else []:
        y = table[(table.tic == x.tic) & (table.period_d == float(p))].iloc[0]
        grid.blank(A, B, t0, y.period_d, y.date_btjd, y.duration_index)
    return A, B, t0


def input_id(x, R, M, A, B, t0):
    """Identify the actual stellar parameters and evidence used to shuffle this signal."""
    h = hashlib.sha256()
    h.update(str((int(x.tic), x.period_d, x.date_btjd, x.duration_index, R, M, BLOCK)).encode())
    for values in (A, B, t0):
        h.update(str((values.shape, values.dtype)).encode())
        h.update(np.ascontiguousarray(values))
    return h.hexdigest()


def cached_draws(filename, key, k, version, n):
    if not os.path.exists(filename):
        return None
    q = pd.read_parquet(filename)
    if q.attrs.get("input_id") != key or len(q) < n:
        return None
    q = q.sort_values("shuffle")
    if not (
        np.array_equal(q.shuffle, np.arange(len(q)))
        and (q.signal == k).all()
        and (q.version == version).all()
        and np.isfinite(q.S).all()
    ):
        return None
    return q.head(n)


def run(job):
    k, version, i0, n = job
    table = pd.read_csv(paths.SIGNALS)
    x = table.iloc[k]
    catalogue = paths.STARS if os.path.isfile(paths.STARS) else paths.DATA + "targets.parquet"
    s = pd.read_parquet(catalogue, filters=[("tic", "==", int(x.tic))]).iloc[0]
    R, M = float(s.RADIUS), grid.mass(s.RADIUS, s.TEFF, s.LOGG)
    A, B, t0 = evidence(x, table)
    if version == "real":
        key = input_id(x, R, M, A, B, t0)
        p = fold2.find(A, B, t0, M, R)[0]
        q = p[np.abs(p[:, 1] / x.period_d - 1) < 0.003] if len(p) else []
        if not len(q) or not np.isfinite(q[0, 0]):
            raise SystemExit(f"TIC {x.tic}: no measured peak at period {x.period_d} d.")
        return k, float(q[0, 0]), float(p[0, 0]), float(p[0, 1]), key
    if version == "removed":
        grid.blank(A, B, t0, x.period_d, x.date_btjd, x.duration_index)
    N, o = A.shape[2], []
    blocks = [np.arange(j, min(j + BLOCK, N)) for j in range(0, N, BLOCK)]
    for i in range(i0, i0 + n):
        g = np.random.default_rng([int(x.tic), round(x.period_d * 1000), i])
        a, b = np.empty_like(A), np.empty_like(B)
        for j in range(len(t0)):
            u = np.concatenate([blocks[m] for m in g.permutation(len(blocks))])
            a[j], b[j] = A[j][:, u], B[j][:, u]
        p = fold2.find(a, b, t0, M, R)[0]
        o.append((k, version, i, *(p[0, :2] if len(p) else (0.0, 0.0))))
    return o


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    if n < 1:
        raise SystemExit("The number of shuffles must be positive.")
    os.makedirs(OUT, exist_ok=True)
    t = pd.read_csv(paths.SIGNALS)
    seven = t.index[t.group == "seven"]
    with cf.ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        real = {r[0]: r[1:] for r in ex.map(run, [(k, "real", 0, 0) for k in seven])}
        rows = []
        for k in seven:
            S, first, first_period, key = real[k]
            print(
                t.tic[k],
                t.period_d[k],
                "S %.2f, strongest peak %.2f at %.4f d" % (S, first, first_period),
                flush=True,
            )
            for version in ("kept", "removed"):
                f = f"{OUT}{t.tic[k]}_{t.period_d[k]:.3f}_{version}.parquet"
                a = time.time()
                q = cached_draws(f, key, k, version, n)
                if q is None:
                    draws = [
                        y
                        for z in ex.map(run, [(k, version, i, min(5, n - i)) for i in range(0, n, 5)])
                        for y in z
                    ]
                    q = pd.DataFrame(draws, columns="signal version shuffle S period_d".split())
                    q.attrs["input_id"] = key
                    q.to_parquet(f)
                r = dict(tic=t.tic[k], period_d=t.period_d[k], S=S, own_transits=version, shuffles=len(q))
                r.update(
                    as_strong=int((q.S >= S).sum()),
                    best=q.S.max(),
                    median=q.S.median(),
                    q99=q.S.quantile(0.99),
                )
                rows.append(r)
                print(
                    "  ",
                    version,
                    r["as_strong"],
                    "of",
                    len(q),
                    "best %.2f" % r["best"],
                    "%.0f s" % (time.time() - a),
                    flush=True,
                )
        pd.DataFrame(rows).to_csv(paths.RESULTS + "shuffles.csv", index=False, float_format="%.6g")
