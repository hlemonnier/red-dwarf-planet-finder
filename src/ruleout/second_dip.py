"""Check 8 again for the stars with several signals: strongest second dip at any phase, with the other signals masked."""

import paths  # noqa: F401, sets the import path
import timing, mixes, numpy as np, pandas as pd, fold

DT = fold.DT


def scan(x, masks=()):
    z = np.load(f"{timing.H}out/ab_{x.tic}.npz")
    A, B, t0 = z["A"][:, x.d].astype(float), z["B"][:, x.d].astype(float), z["t0"]
    D = fold.DUR[x.d] * DT
    for P, ep, w in masks:
        for s in range(len(t0)):
            t = t0[s] + np.arange(A.shape[1]) * DT
            k = np.abs((t - ep + P / 2) % P - P / 2) < w
            A[s][k] = 0
            B[s][k] = 0
    ph = np.arange(0, x.P, DT)
    r = []
    for h in ph:
        a, b, n, _ = fold.exact(A, B, t0, x.P, (x.ep + h - t0.min()) % x.P)
        r.append((h / x.P, a / np.sqrt(b) if b > 0 else 0, a / b * 1e6 if b > 0 else 0, n))
    r = np.array(r)
    far = np.minimum(r[:, 0], 1 - r[:, 0]) * x.P > 1.5 * D
    k = r[far]
    i = k[:, 1].argmax()
    j = k[:, 1].argmin()
    return r[0], k[i], k[j]


if __name__ == "__main__":
    o = []
    for tic, L in mixes.others().items():
        for name, m in (("as is", ()), ("other signals masked", L)):
            _, dip, rise = scan(mixes.ours(tic), m)
            o.append(dict(tic=tic, data=name, phase=dip[0], S=dip[1], ppm=dip[2], strongest_rise=-rise[1]))
    o = pd.DataFrame(o)
    o.to_parquet(timing.H + "out/second_dip.parquet")
    print(o.round(2).to_string())
