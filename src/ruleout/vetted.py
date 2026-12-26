"""Odd and even transits, second dip, rotation and shape of each signal, as vet.py measures them for the search, without the star's other
signals. Writes data/large/pass2.parquet, which single_transits.py reads."""

import paths
import numpy as np, pandas as pd

import stars, timing, vet

if __name__ == "__main__":
    o = []
    for x in timing.s.itertuples():
        A, B, F, t0, sec = timing.evidence(x)
        X = np.load(f"{paths.WORK}out/ab_{x.tic}.npz")["X"]
        r = vet.check(A, B, F, X, t0, sec, x.P, x.ep, x.d, stars.mass(x), float(x.RADIUS))
        o.append(dict(tic=x.tic, P=x.P, **{k: v for k, v in r.items() if k != "sect"}))
    o = pd.DataFrame(o)
    o.to_parquet(stars.FOLDER + "pass2.parquet")
    print(o.round(3).T.to_string())
