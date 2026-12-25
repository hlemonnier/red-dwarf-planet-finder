"""Table of every single transit of a signal: sector, date, depth and its error."""

import paths  # noqa: F401, sets the import path
import unseen, timing, numpy as np, fold, pandas as pd


def table(x, P=None, ep=None):
    R = [(r, True) for r in unseen.load(x, True)] + [(r, False) for r in unseen.load(x, False)]
    G, L, D = timing.grid(x, [r["T"][0] for r, _ in R])
    j = L.argmin()
    P = P or G[j, 0]
    ep = ep or G[j, 1]
    o = []
    for r, u in R:
        for k in range(int(np.ceil((r["T"][0] - ep) / P)), int(np.floor((r["T"][-1] - ep) / P)) + 1):
            i = int(round((ep + k * P - r["T"][0]) / fold.DT))
            if i < len(r["T"]) and r["B"][i] > 0:
                o.append(
                    (
                        r["sector"],
                        "new" if u else "old",
                        k,
                        ep + k * P,
                        r["A"][i] / r["B"][i] * 1e6,
                        1e6 / np.sqrt(r["B"][i]),
                    )
                )
    return pd.DataFrame(o, columns="sector set k t ppm err".split()).sort_values("t"), P, ep, D
