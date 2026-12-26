"""Amendment 5: the shape limits that separate a transit from the waves of a variable star. They were set on known planets only."""

import paths
import numpy as np, pandas as pd


def why(r):
    n = lambda k: r[k].astype(float)
    with np.errstate(all="ignore"):
        q = {
            "too long": n("T14") > 1.3 * n("Tmax") + 0.35,
            "waves": (n("rms_S") > 2.2) & (n("S") < 30),
            "no baseline": n("rms_S").isna() | (n("rms_S") == 0) | n("Prot").isna(),
        }
    o = pd.Series("", index=r.index)
    for k, v in q.items():
        o = o.where(~(v.fillna(False) & (o == "")), k)
    return o


if __name__ == "__main__":
    r = pd.read_parquet(paths.TABLES + "after_rules.parquet")
    o = pd.read_parquet(paths.DATA + "lists/official.parquet", columns=["tic", "P", "disposition"])
    o = o[o.disposition.isin(["CP", "KP", "confirmed"])]
    m = r.merge(o, on="tic", suffixes=("", "_o"))
    m = m[(m.P_o / m.P - 1).abs() < 0.002].drop_duplicates("key")
    print("known planets refused:", why(m).value_counts().to_dict(), "of", len(m))
