"""Has somebody already written down this signal? Searches the tables and the JSON files of papers, Zenodo records and GitHub repositories.

data/large/lists/ holds what was collected on 25 December 2026, one row for each star and period (or date) of a source:
unofficial.parquet (rows that a source chose to list), raw_peaks.parquet (peaks that nobody chose), unsorted.parquet (other tables of the same
sources), json_github.parquet and json_zenodo.parquet.
usage: reported.py [TIC period date]   without arguments: writes tables/reported.parquet for the signals on the right star"""

import sys

import paths
import numpy as np, pandas as pd

L = paths.DATA + "lists/"
RATIO = {"same": (1,), "harmonic": (0.5, 2, 1 / 3, 3, 2 / 3, 1.5)}


def btjd(t):
    t = pd.to_numeric(t, errors="coerce").astype(float)
    return t.where(t < 2.4e6, t - 2457000)


def tables(q):
    """rows with the same period, a harmonic, or without a period but with a date on our transits. q: tic, P, ep"""
    A = []
    for f in ("unofficial", "raw_peaks", "unsorted"):
        d = pd.read_parquet(f"{L}{f}.parquet", filters=[("tic", "in", set(q.tic.astype(int)))])
        A.append(d[["tic", "P", "T0", "source"]].assign(table=f))
    A = {t: g for t, g in pd.concat(A, ignore_index=True).groupby("tic")}
    out = []
    for x in q.itertuples():
        g = A.get(x.tic)
        if g is None:
            continue
        ph = ((g.T0 - x.ep) / x.P + 0.5) % 1 - 0.5
        same = (g.P / x.P - 1).abs() < 5e-3
        other = np.any([(g.P / (x.P * r) - 1).abs() < 3e-3 for r in RATIO["harmonic"]], 0)
        alone = g.P.isna() & ((ph.abs() < max(0.3 / x.P, 0.02)) | ((g.T0 - x.ep).abs() < 0.3))
        on_date = (ph.abs() * x.P < 0.3) | (ph.abs() < 0.03) | ph.isna()
        g = g.assign(match=np.select([same, other, alone], ["same", "harmonic", "date"], ""))
        out.append(g[(g.match != "") & (on_date | (g.match == "harmonic"))].assign(key=x.key))
    return pd.concat(out, ignore_index=True)


def json_files(q):
    J = [
        pd.read_parquet(f"{L}json_{f}.parquet", filters=[("tic", "in", set(q.tic.astype(int)))])
        for f in ("github", "zenodo")
    ]
    J = {t: g for t, g in pd.concat(J, ignore_index=True).groupby("tic")}
    out = []
    for x in q.itertuples():
        g = J.get(x.tic)
        if g is None:
            continue
        t = btjd(g.T0)
        t = t.where(t < 5e4, t - 50000)
        dt = ((t - x.ep) / x.P + 0.5) % 1 * x.P - 0.5 * x.P
        near = lambda R: np.any([(g.P / (x.P * r) - 1).abs() < 5e-3 for r in R], 0)
        same, other = near(RATIO["same"]), near(RATIO["harmonic"])
        on_date = (dt.abs() < 0.3) | (dt.abs() < 0.03 * x.P) | dt.isna()
        g = g.assign(match=np.select([same, other], ["same", "harmonic"], ""), table="json", source=g.repo)
        out.append(g[(same & on_date) | other].assign(key=x.key))
    return pd.concat(out, ignore_index=True)[["tic", "P", "T0", "source", "table", "match", "key"]]


def look(q):
    return pd.concat([tables(q), json_files(q)], ignore_index=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        q = pd.DataFrame(
            dict(tic=[int(sys.argv[1])], P=[float(sys.argv[2])], ep=[float(sys.argv[3])], key=[0])
        )
        print(look(q).drop(columns="key").to_string())
    else:
        r = pd.read_parquet(paths.TABLES + "after_rules.parquet")
        q = r[(r.official == False) & (r.pixr == "") & (r.shared == "")]  # noqa: E712
        m = look(q)
        o = pd.DataFrame(dict(key=q.key))
        o["in_tables"] = o.key.isin(m.key[m.table == "unofficial"])
        o["in_json"] = o.key.isin(m.key[m.table == "json"])
        o["in_raw_lists"] = o.key.isin(m.key[m.table.isin(["raw_peaks", "unsorted"])])
        print(len(o), "signals;", o.drop(columns="key").sum().to_dict())
        o.to_parquet(paths.TABLES + "reported.parquet")
