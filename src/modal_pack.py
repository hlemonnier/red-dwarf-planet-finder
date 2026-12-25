import modal

app = modal.App("planet-finder-pack")
vol = modal.Volume.from_name("planet-finder")
img = modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "pandas", "pyarrow")


@app.function(image=img, volumes={"/v": vol}, cpu=4.0, memory=16000, timeout=1800)
def pack(fold):
    """one file per half of the stars, float16, in star order"""
    import numpy as np, pandas as pd, glob, shutil, os, concurrent.futures as cf, time

    t = time.time()
    n = len(glob.glob("/v/lc/M*.parquet"))
    Ms = [pd.read_parquet(f"/v/lc/M{i:04d}.parquet") for i in range(n)]
    K = [((m.tic % 2) == fold).values for m in Ms]
    N = sum(k.sum() for k in K)
    o = np.cumsum([0] + [k.sum() for k in K])
    F = np.empty((N, 3, 4200), np.float16)
    X = np.empty((N, 5, 4200), np.float16)

    def one(i):
        F[o[i] : o[i + 1]] = np.load(f"/v/lc/F{i:04d}.npy")[K[i]]
        X[o[i] : o[i + 1]] = np.load(f"/v/lc/X{i:04d}.npy")[K[i]]

    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(one, range(n)))
    print("read", time.time() - t, flush=True)
    os.makedirs("/v/pack", exist_ok=True)
    np.save(f"/v/pack/F{fold}.npy", F)
    np.save(f"/v/pack/X{fold}.npy", X)
    pd.concat([m[k] for m, k in zip(Ms, K)], ignore_index=True).to_parquet(f"/v/pack/M{fold}.parquet")
    vol.commit()
    print(N, time.time() - t, flush=True)
    return int(N)


@app.local_entrypoint()
def main():
    print(list(pack.map([0, 1])))
