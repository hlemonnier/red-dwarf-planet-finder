"""Weaker first peaks (S from 6 to 7) worth the test on unread sectors: a planet of that strength could pass it.

usage: weak_select.py -> tables/weak.parquet, then: unread.py data/large/tables/weak.parquet data/large/tables/unread_weak.parquet 4"""

import glob

import paths
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

EXPECTED = 3.0  # strength that the signal should have in the unread sectors


def xyz(s):
    a, d = np.radians(s.RA_OBJ.values), np.radians(s.DEC_OBJ.values)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


if __name__ == "__main__":
    T = pd.read_parquet(paths.STARS).set_index("tic")
    K = pd.read_parquet(paths.LIGHT_CURVES)
    R = []
    for f in sorted(glob.glob(f"{paths.SEARCH}/res/*.p.parquet")):
        n = int(f.split("/")[-1][:4])
        if n < 900:
            p = pd.read_parquet(f)
            p = p[(p["rank"] == 0) & (p.S >= 6) & (p.S < 7) & (p.P > 1) & (p.nt >= 3) & (p.share < 0.6)]
            R.append(p.assign(shard=n))
    w = pd.concat(R, ignore_index=True)
    # a sector was unread for a star if another star within 0.6 degrees was read in it
    X = xyz(T.loc[w.tic])
    read = K.groupby("tic").sector.agg(set)
    w["unread"] = 0
    for s, g in K.groupby("sector"):
        d, _ = cKDTree(xyz(T.loc[g.tic])).query(X, distance_upper_bound=np.radians(0.6))
        w["unread"] += np.isfinite(d) & np.array([s not in read[t] for t in w.tic])
    w["nsr"] = [len(read[t]) for t in w.tic]
    w["exp0"] = 0.75 * w.S * np.sqrt(w.unread / w.nsr)
    print(len(w), "peaks,", (w.exp0 >= EXPECTED).sum(), "worth the test")
    w = w[w.exp0 >= EXPECTED].reset_index(drop=True)
    w.to_parquet(paths.TABLES + "weak.parquet")
