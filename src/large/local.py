"""The period search on this machine, from the network outputs kept on the volume of modal_large.py. usage: local.py [nproc]

Shards in a fixed random order; the shuffled control is made on the first 65 of them (10%)."""

import os, sys, time, threading

os.environ["OMP_NUM_THREADS"] = os.environ["NUMBA_NUM_THREADS"] = "1"
import paths
import numpy as np, pandas as pd, concurrent.futures as cf

V = paths.SEARCH
N = 647  # shards
THR = 7.0  # floor of the plan; the final threshold comes from the shuffled control
ORDER = np.random.default_rng(11).permutation(N)
CTRL = set(ORDER[:65].tolist())


def star():
    return pd.read_parquet(paths.STARS).set_index("tic")


_s = {}


def work(i):
    import stages, vetrun

    if not _s:
        _s["s"] = star()
    t = time.time()
    r = stages.search(V, i, _s["s"])
    if i in CTRL:
        stages.search(V, i, _s["s"], scr=True, out="scr")
    for res in ("res", "scr")[: 2 if i in CTRL else 1]:
        o = f"{V}/{res}/{i:04d}.v2.parquet"
        if not os.path.exists(o):
            p2 = vetrun.second(V, i, _s["s"], THR, res, res == "scr")
            d = vetrun.shard(V, i, _s["s"], THR, res, res == "scr", extra=p2)
            (d if len(d) else pd.DataFrame(columns=["tic", "P"])).to_parquet(o)
    t1 = time.time()
    v = vetrun.shard(V, i, _s["s"], THR)
    w = vetrun.shard(V, i, _s["s"], THR, res="scr", scr=True) if i in CTRL else (0, 0, 0)
    for d in ("ab", "lc"):
        os.remove(f"{V}/{d}/{i:04d}.npz")
    return i, r[1], v[1], w[1], round(t1 - t), round(time.time() - t1)


def main(np_):
    import modal

    vol = modal.Volume.from_name("planet-finder-large")
    for d in ("ab", "lc", "res", "scr"):
        os.makedirs(f"{V}/{d}", exist_ok=True)
    done = lambda i: (
        os.path.exists(f"{V}/res/{i:04d}.v2.parquet")
        and (i not in CTRL or os.path.exists(f"{V}/scr/{i:04d}.v2.parquet"))
        and os.path.exists(f"{V}/res/{i:04d}.v.parquet")
        and (i not in CTRL or os.path.exists(f"{V}/scr/{i:04d}.v.parquet"))
    )
    todo = [int(i) for i in ORDER if not done(int(i))]
    room = threading.Semaphore(np_ + 4)

    def get(i):
        room.acquire()
        for f, k in (("lc", "parquet"), ("lc", "npz"), ("ab", "npz")):
            p = f"{V}/{f}/{i:04d}.{k}"
            if os.path.exists(p):
                continue
            for a in range(6):
                try:
                    with open(p + ".tmp", "wb") as o:
                        for b in vol.read_file(f"{f}/{i:04d}.{k}"):
                            o.write(b)
                    os.rename(p + ".tmp", p)
                    break
                except Exception as e:
                    print("retry", i, repr(e)[:100], flush=True)
                    time.sleep(3 * 2**a)
        return i

    t0 = time.time()
    n = 0
    with cf.ThreadPoolExecutor(2) as dl, cf.ProcessPoolExecutor(np_) as ex:

        def chain(f):
            g = ex.submit(work, f.result())
            g.add_done_callback(end)

        def end(g):
            nonlocal n
            room.release()
            n += 1
            try:
                print(n, len(todo), *g.result(), round(time.time() - t0), flush=True)
            except Exception as e:
                print("ERR", repr(e)[:300], flush=True)

        F = [dl.submit(get, i) for i in todo]
        for f in F:
            chain(f)
    print("finished", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
