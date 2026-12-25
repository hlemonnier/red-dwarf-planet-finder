"""Evidence of the network that never saw the star, for each star of the list."""

import paths
import numpy as np, pandas as pd, pipeline as pl, search_star

s = pd.read_parquet(paths.SIGNALS)
for t in s.tic.unique():
    F, X, t0, sec = search_star.download(int(t))
    A, B = pl.clean(*pl.ab_net(pl.load_net(f"data/models/final_{1 - int(t % 2)}.pt"), F, X), F)
    np.savez(
        f"{paths.WORK}out/ab_{t}.npz",
        A=A.astype(np.float32),
        B=B.astype(np.float32),
        F=F.astype(np.float32),
        X=X.astype(np.float32),
        t0=t0,
        sec=sec,
    )
