"""Test 2: official candidates (TOI) around the stars of the sample. usage: known.py data/toi_net.parquet data/toi_classic.parquet"""

import sys, numpy as np, pandas as pd
import score

T = pd.read_parquet("data/tce.parquet")
d = pd.concat([pd.read_parquet(f) for f in sys.argv[1:]])
d = d[d.inj == 0]
M = pd.concat([pd.read_parquet(f"data/pack/M{f}.parquet") for f in (0, 1)])
S = pd.read_parquet("data/targets.parquet").set_index("tic")
k = T[T.toi.notna()].sort_values("mes").groupby("toi").last().reset_index()
k = k[(k.P > 0.5) & (k.P < 30)]
r = []
for x in k.itertuples():
    t = M[M.tic == x.tic].t0.values
    n = sum(max(0, int((a + 27 - x.T0) // x.P) - int(np.ceil((a - x.T0) / x.P)) + 1) for a in t)
    if n < 3:
        continue
    o = dict(toi=x.toi, tic=x.tic, P=x.P, rp=x.rp, mes=x.mes, n=n, nsec=len(t))
    for m, g in d[d.tic == x.tic].groupby("method"):
        h = g[[any(abs(p / (x.P * q) - 1) < 0.005 for q in (0.5, 1, 2)) for p in g.Pf]]
        o[m] = h.S.max() if len(h) else 0.0
    r.append(o)
r = pd.DataFrame(r).fillna(0)
r.to_parquet("data/known.parquet")
print(len(r), "candidates,", r.tic.nunique(), "stars")
if __name__ == "__main__":
    for m, t in score.limits().items():
        print(m, "any peak", (r[m] > 0).sum(), f"above its limit of {t:.2f}", (r[m] > t).sum())
