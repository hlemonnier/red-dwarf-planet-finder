"""Automatic rules of src/select_c.py on the signals of the search, and the threshold from the shuffled control.

usage: select_rules.py -> tables/signals_s7.parquet, tables/control.parquet"""

import glob

import paths
import numpy as np, pandas as pd, select_c

COLUMNS = ["tic", "RA_OBJ", "DEC_OBJ", "RADIUS"]


def rules(v):
    """select_c reads its stars from the file of the red dwarfs: give it ours"""
    read = pd.read_parquet
    ours = read(paths.STARS, columns=COLUMNS)
    pd.read_parquet = lambda f, *a, **k: ours if f == "data/targets.parquet" else read(f, *a, **k)
    try:
        return select_c.rules(v)
    finally:
        pd.read_parquet = read


def load(kind):
    """signals of all shards with the rule that stops them. kind: res (the search) or scr (the shuffled control).

    The first pass keeps five peaks of a star, nearly always aliases of the strongest, so only that one counts;
    further signals come from the passes made after it was removed, unless they are harmonics of it"""
    F = sorted(glob.glob(f"{paths.SEARCH}/{kind}/*.v2.parquet"))
    shard = lambda f: int(f.split("/")[-1][:4])
    v = pd.concat([pd.read_parquet(f.replace(".v2.", ".v.")).assign(shard=shard(f), npass=1) for f in F])
    w = [pd.read_parquet(f).assign(shard=shard(f), npass=2) for f in F]
    w = pd.concat([x for x in w if len(x)], ignore_index=True)
    first = v.sort_values("score", ascending=False).drop_duplicates("tic").set_index("tic").P
    m = w.tic.map(first) / w.P
    w["resid"] = np.any([np.abs(m / (a / b) - 1) < 0.003 for a in range(1, 6) for b in range(1, 6)], 0)
    v = pd.concat([v[v["rank"] == 0], w[~w.resid]], ignore_index=True)
    if "err" in v:
        v = v[v.err.isna()]
    return rules(v.reset_index(drop=True))


def once(v):
    """the stars of sectors 97 and 98 were searched twice: keep the second time, which read those sectors whole"""
    k = pd.read_parquet(paths.LIGHT_CURVES)
    again = set(k.tic[k.sector.isin((97, 98))])
    return v[~v.tic.isin(again) | (v.shard >= 900)]


if __name__ == "__main__":
    known = pd.read_parquet(paths.DATA + "lists/official.parquet", columns=["tic"]).tic.dropna()
    known = set(known.astype("int64"))
    c = load("scr")
    c = c[~c.tic.isin(known)]
    n = 0  # stars of the control on no official list
    for f in glob.glob(f"{paths.SEARCH}/scr/*.p.parquet"):
        n += (~pd.Series(pd.read_parquet(f, columns=["tic"]).tic.unique()).isin(known)).sum()
    k = c[c.reason == ""]
    grid = np.arange(7, 60.01, 0.1)
    thr = next(s for s in grid if (k.S >= s).sum() / n * 1e4 <= 1)
    print(
        f"control: {n} stars, {len(k)} signals after the rules; 1 false alarm in 10,000 stars at S = {thr:.1f}"
    )
    c.to_parquet(paths.TABLES + "control.parquet")
    v = once(load("res"))
    v = v[v.S >= 7]
    v.to_parquet(paths.TABLES + "signals_s7.parquet")
    print(f"search: {len(v)} signals on {v.tic.nunique()} stars, {(v.reason == '').sum()} pass the rules")
    print(pd.DataFrame(dict(control=c.reason.value_counts(), search=v.reason.value_counts())).to_string())
