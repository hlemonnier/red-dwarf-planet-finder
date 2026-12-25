"""Build the light curve dataset on Modal, next to NASA's bucket: 10-minute grids, one shard per 600 light curves."""

import modal

app = modal.App("planet-finder")
vol = modal.Volume.from_name("planet-finder", create_if_missing=True)
img = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "astropy", "requests", "pandas", "pyarrow")
    .add_local_file("src/lc.py", "/root/lc.py")
)


@app.function(
    image=img, volumes={"/v": vol}, cpu=1.0, memory=1024, max_containers=60, timeout=1200, retries=2
)
def shard(i, rows):
    import requests, numpy as np, pandas as pd, lc, concurrent.futures as cf, os

    os.makedirs("/v/lc", exist_ok=True)
    S = requests.Session()

    def get(k):
        for a in range(5):
            try:
                r = S.get("https://stpubdata.s3.us-east-1.amazonaws.com/" + k, timeout=60)
                r.raise_for_status()
                return r.content
            except Exception:
                pass

    F, X, M = [], [], []
    with cf.ThreadPoolExecutor(6) as ex:
        for (tic, sec, k), b in zip(rows, ex.map(lambda r: get(r[2]), rows)):
            try:
                o = lc.grid(b)
            except Exception as e:
                o = None
            if o is None:
                continue
            g, m = o
            f, x = lc.split(g)
            F.append(f)
            X.append(x.astype(np.float16))
            cf_ = m.pop("cf")
            M.append(dict(tic=tic, sector=sec, **m, c1=cf_[2], c2=cf_[1], c3=cf_[0]))
    np.save(f"/v/lc/F{i:04d}.npy", np.array(F, np.float32))
    np.save(f"/v/lc/X{i:04d}.npy", np.array(X))
    pd.DataFrame(M).to_parquet(f"/v/lc/M{i:04d}.parquet")
    vol.commit()
    return i, len(M), len(rows)


@app.local_entrypoint()
def main(n: int = 0):
    import pandas as pd

    d = pd.read_parquet("data/todo.parquet")
    R = [(int(a), int(b), c) for a, b, c in zip(d.tic, d.sector, d.key)]
    J = [(i, R[j : j + 600]) for i, j in enumerate(range(0, len(R), 600))]
    if n:
        J = J[:n]
    ok = 0
    for i, a, b in shard.starmap(J, order_outputs=False):
        ok += a
    print("light curves", ok, "of", sum(len(x[1]) for x in J))
