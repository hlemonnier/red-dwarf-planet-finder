"""The two tables that define the sample, from the lists of light curves (list_lc.py) and the star headers (headers.py).
Writes data/targets.parquet, one row per star, and data/todo.parquet, one row per light curve."""

import glob, pandas as pd


def tables():
    h = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/hdr_*.parquet"))])
    lc = pd.concat([pd.read_parquet(f) for f in glob.glob("data/list/*.parquet")])
    dwarf = h.TEFF.between(2300, 3950) & h.RADIUS.between(0.08, 0.68) & ~(h.LOGG <= 4.3) & (h.TESSMAG < 14)
    s = h[dwarf]
    lc = lc[lc.tic.isin(s.tic)].sort_values(["tic", "sector"])
    n = lc.groupby("tic").sector.agg(nsec="count", last="max").reset_index()
    return s.merge(n, on="tic"), lc


if __name__ == "__main__":
    s, lc = tables()
    print(len(s), "stars,", len(lc), "light curves")
    s.to_parquet("data/targets.parquet")
    lc.to_parquet("data/todo.parquet")
