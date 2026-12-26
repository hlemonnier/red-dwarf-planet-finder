"""Second reading of the stars seen in sectors 97 and 98: those sectors last up to 58 days and the main run read their first 29 only.
Every light curve of these stars is read again, the long ones as two pieces, then searched and checked like the others (shards 900 and up).
usage: long_sectors.py nproc"""

import os, sys, time, threading

os.environ["OMP_NUM_THREADS"] = os.environ["NUMBA_NUM_THREADS"] = "1"
import paths
import numpy as np, pandas as pd, concurrent.futures as cf, stages

V = paths.SEARCH
LONG = (97, 98)


def shards(n=600):
    k = pd.read_parquet(paths.LIGHT_CURVES)
    k = k[k.tic.isin(k[k.sector.isin(LONG)].tic)]
    out = []
    for f in (0, 1):
        q = k[k.tic % 2 == f].sort_values(["tic", "sector"])
        c = q.groupby("tic").size()
        g = (c.cumsum() - 1) // n
        for _, t in c.groupby(g):
            out.append((900 + len(out), f, q[q.tic.isin(t.index)]))
    return out


def build(V, i, rows):
    """light curves of these rows (tic, sector, key), two for each of the long sectors"""
    os.makedirs(f"{V}/lc", exist_ok=True)
    import http.client, lcfast

    p = f"{V}/lc/{i:04d}.npz"
    if os.path.exists(p):
        return
    loc = threading.local()

    def one(r):
        for a in range(6):
            try:
                c = getattr(loc, "c", None) or http.client.HTTPSConnection(stages.B[8:-1], timeout=60)
                loc.c = c
                c.request("GET", "/" + r.key)
                q = c.getresponse()
                b = q.read()
                if q.status != 200 or len(b) != int(q.headers["Content-Length"]):
                    raise OSError(q.status)
                break
            except Exception:
                loc.c = None
                time.sleep(0.3 * 2**a)
        else:
            return []
        o = []
        for seg in (0, 1) if r.sector in LONG else (0,):
            try:
                g = lcfast.grid(b, seg)
            except Exception:
                g = None
            if g is not None:
                f, x = lcfast.split(g[0])
                o.append(
                    (
                        dict(tic=r.tic, sector=r.sector, **g[1]),
                        f[0],
                        (f[1:] - f[0]).astype(np.float16),
                        x.astype(np.float16),
                    )
                )
        return o

    with cf.ThreadPoolExecutor(8) as ex:
        R = [y for z in ex.map(one, list(rows.itertuples())) for y in z]
    pd.DataFrame([r[0] for r in R]).to_parquet(f"{V}/lc/{i:04d}.parquet")
    np.savez(
        p,
        f=np.array([r[1] for r in R], np.float32),
        h=np.array([r[2] for r in R]),
        x=np.array([r[3] for r in R]),
    )


_s = {}


def work(a):
    import vetrun, torch, local

    torch.set_num_threads(1)
    i, f, rows = a
    if os.path.exists(f"{V}/res/{i:04d}.v2.parquet"):
        return i, 0, 0, 0
    if not _s:
        _s["s"] = local.star()
    t = time.time()
    build(V, i, rows)
    t1 = time.time()
    stages.infer(V, [i], "large", f)
    t2 = time.time()
    stages.search(V, i, _s["s"])
    d = vetrun.shard(V, i, _s["s"], 7.0, extra=vetrun.second(V, i, _s["s"], 7.0))
    vetrun.shard(V, i, _s["s"], 7.0)
    (d if len(d) else pd.DataFrame(columns=["tic", "P"])).to_parquet(f"{V}/res/{i:04d}.v2.parquet")
    for d in ("ab", "lc"):
        os.remove(f"{V}/{d}/{i:04d}.npz")
    return i, round(t1 - t), round(t2 - t1), round(time.time() - t2)


if __name__ == "__main__":
    stages.link_networks(V)
    J = shards()
    print(len(J), "shards")
    with cf.ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for r in ex.map(work, J):
            print(*r, flush=True)
