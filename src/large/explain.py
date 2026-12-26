"""Amendment 5: do the dips of a signal belong to another signal of the same star that is already listed?

usage: explain.py signals.csv folder   (tic, P, ep, d; folder made by star_data.py)
Prints the largest share of our evidence that falls on the listed dates of one other signal; above one half, the signal is already known."""

import sys

import paths
import numpy as np, pandas as pd, fold2


def share(x, z, listed):
    """x: one signal; z: evidence of its star; listed: official signals of the star"""
    d, t0 = int(x.d), z["t0"]
    D = fold2.DUR[d] * fold2.DT
    e = fold2.events(z["a"].astype(float), z["b"].astype(float), t0, d, x.P, (x.ep - t0.min()) % x.P)
    best = (0.0, "")
    if not len(e):
        return best
    t = t0[e[:, 0].astype(int)] + e[:, 2] * fold2.DT
    a = np.clip(e[:, 3], 0, None)
    for k in listed.itertuples():
        if abs(k.P / x.P - 1) < 0.002:
            continue
        n = np.round((t - k.T0) / k.P)
        w = min(0.6 * D + 0.04 + 3 * np.nan_to_num(k.P_err) * np.abs(n).max(), 0.35)
        if 2 * w / k.P < 0.25:  # else chance alone would explain too much
            s = a[np.abs(t - k.T0 - n * k.P) < w].sum() / max(a.sum(), 1e-9)
            best = max(best, (s, f"{k.name}, {k.P:.3f} d"))
    return best


if __name__ == "__main__":
    q = pd.read_csv(sys.argv[1])
    o = pd.read_parquet(paths.DATA + "lists/official.parquet", columns=["tic", "name", "P", "T0", "P_err"])
    o = o[(o.P > 0) & o["T0"].notna()]
    q["share"], q["listed"] = zip(
        *[share(x, np.load(f"{sys.argv[2]}/star/{x.tic}.npz"), o[o.tic == x.tic]) for x in q.itertuples()]
    )
    print(q.to_string())
