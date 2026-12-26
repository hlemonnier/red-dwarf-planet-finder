"""Light curves and network evidence of a few stars, without the shards of the full search. usage: star_data.py signals.csv [folder]

Writes folder/lc, folder/ab (two shards: 0 even, 1 odd TIC numbers) and folder/star/TIC.npz with the evidence of each star:
a, b (light curve, duration, 10-minute bin), t0 (start of each row, BJD - 2457000), sec."""

import os, sys

import paths
import numpy as np, pandas as pd, long_sectors, stages


def get(tics, V):
    k = pd.read_parquet(paths.LIGHT_CURVES)
    k = k[k.tic.isin(set(tics))].sort_values(["tic", "sector"])
    stages.link_networks(V)
    os.makedirs(f"{V}/star", exist_ok=True)
    for f in (0, 1):
        r = k[k.tic % 2 == f]
        if not len(r):
            continue
        for old in (f"{V}/lc/{f:04d}.npz", f"{V}/ab/{f:04d}.npz"):  # left by a call for other stars
            if os.path.exists(old):
                os.remove(old)
        long_sectors.build(V, f, r)
        stages.infer(V, [f], "large", f)
        z = np.load(f"{V}/ab/{f:04d}.npz")
        s = z["s"].astype(float)
        M = pd.read_parquet(f"{V}/lc/{f:04d}.parquet")
        for tic, g in M.groupby("tic").indices.items():
            g = g[np.argsort(M.t0.values[g])]
            S = s[g][:, None, None]
            np.savez(
                f"{V}/star/{tic}.npz",
                a=(z["a"][g] / S).astype(np.float32),
                b=(z["b"][g] / S**2).astype(np.float32),
                t0=M.t0.values[g].astype(float),
                sec=M.sector.values[g],
            )


if __name__ == "__main__":
    get(pd.read_csv(sys.argv[1]).tic, sys.argv[2] if len(sys.argv) > 2 else paths.DATA + "stars")
