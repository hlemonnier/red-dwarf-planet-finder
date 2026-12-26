"""Signals that pass the rules: are they on an official list, and if not, does the star itself make the dip?

usage: pixel_test.py -> tables/after_rules.parquet (pixr says what the pixels object, empty if nothing)"""

import os, concurrent.futures as cf

os.environ["OMP_NUM_THREADS"] = os.environ["NUMBA_NUM_THREADS"] = "1"
import paths
import numpy as np, pandas as pd, fold2, vetrun
from lookup import lookup_many

PIXELS = paths.TABLES + "pixels.parquet"  # finished tests, to resume


def key(d):
    return d.tic.astype(str) + "_" + d.P.round(5).astype(str)


def jobs(q, m):
    """the m sectors where the depth is known best"""
    k = pd.read_parquet(paths.LIGHT_CURVES)
    G = {t: x for t, x in k[k.tic.isin(q.tic)].groupby("tic")}
    T = pd.read_parquet(paths.STARS).set_index("tic")
    J = []
    for x in q.itertuples():
        e = {int(u.split(":")[0]): float(u.split("+-")[1]) for u in x.sectors.split(",")}
        g = G[x.tic]
        g = g[g.sector.isin(e)]
        g = g.assign(e=g.sector.map(e)).sort_values("e").head(m)
        s = T.loc[x.tic]
        where = (float(s.RA_OBJ), float(s.DEC_OBJ), float(s.TESSMAG))
        D = fold2.DUR[int(x.d)] * fold2.DT
        J.append((int(x.tic), float(x.P), float(x.ep), D, *where, list(zip(g.sector.astype(int), g.key))))
    return J


def objection(d):
    """limits of amendment 3"""
    n = lambda k: d[k].astype(float) if k in d else pd.Series(np.nan, d.index)
    return np.select(
        [
            n("pix_n").isna() | (n("pix_n") == 0),
            n("pix_snr") < 3,
            n("pix_dchi") > 9,
            (n("pix_off") > 15) & (n("pix_free") > 16),
        ],
        ["no pixels", "not seen", "another star", "off the star"],
        "",
    )


def listed(r):
    """official: planets, candidates and eclipsing binaries; nasa: signals of NASA's own search; near: either within 2 arcminutes"""
    m = lookup_many(r.rename(columns={"ep": "T0"})[["tic", "P", "T0"]])
    star = m["where"] == "star"
    for k, g in dict(
        official=star & (m.table == "official"), nasa=star & (m.table != "official"), near=~star
    ).items():
        r[k] = r.index.isin(m.row[g])
    return r


if __name__ == "__main__":
    v = pd.read_parquet(paths.TABLES + "signals_s7.parquet")
    r = v[v.reason == ""].assign(key=key).drop_duplicates("key").reset_index(drop=True)
    r = listed(r)
    c = pd.read_parquet(PIXELS) if os.path.exists(PIXELS) else pd.DataFrame(columns=["key"])
    q = r[~r.official & ~r.key.isin(c.key)]
    print(
        len(r), "pass the rules,", (~r.official).sum(), "on no official list,", len(q), "to test", flush=True
    )
    with cf.ThreadPoolExecutor(4) as ex:
        for n, (k, o) in enumerate(zip(q.key, ex.map(vetrun.pix, jobs(q, 3))), 1):
            c = pd.concat([c, pd.DataFrame([dict(o, key=k)])], ignore_index=True)
            if n % 10 == 0 or n == len(q):
                c.to_parquet(PIXELS)
    r = r.merge(c.drop(columns=["tic", "P"]), on="key", how="left")
    r["pixr"] = np.where(r.official, "", objection(r))
    r.to_parquet(paths.TABLES + "after_rules.parquet")
    print(r[~r.official].pixr.value_counts().to_string())
