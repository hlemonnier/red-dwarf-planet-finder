"""Has somebody already written down this signal? Searches the tables and the JSON files of papers, Zenodo records and GitHub repositories.

data/large/lists/ holds what was collected on 25 December 2026, one row for each star and period (or date) of a source:
unofficial.parquet (rows that a source chose to list), raw_peaks.parquet (peaks that nobody chose), unsorted.parquet (other tables of the same
sources), json_github.parquet and json_zenodo.parquet. sources.csv gives the name, author, link and date of each source.
usage: reported.py                   writes tables/reported.parquet for the signals on the right star
       reported.py TIC period date   prints every entry about one signal
       reported.py names             after tables.py: writes results/large/reported_by.csv, who has each signal of unlisted.csv in a list,
                                     and puts the names in the last column of unlisted.csv"""

import sys

import paths
import numpy as np, pandas as pd

L = paths.DATA + "lists/"
RATIO = {"same": (1,), "harmonic": (0.5, 2, 1 / 3, 3, 2 / 3, 1.5)}
LABEL = {  # what the source calls its entry
    "candidate": "candidate",
    "weak": "lead, not called a candidate",
    "signal": "detection without a verdict",
    "text": "named in a text",
    "eb": "eclipsing binary",
    "rejected": "rejected",
    "": "entry of a data file",
}
MATCH = {
    "same": "same period",
    "date": "same date, no period",
    "harmonic": "multiple or fraction of the period",
}
# entries that the rule below misses, found by hand: tic, our period, source, author, link, date, their period, label, match
BY_HAND = [
    (32032816, 8.140323, "Lastovka et al. 2026, Zenodo 23504163", "Lastovka, Matthew; et al.")
    + ("https://zenodo.org/records/23504163", "2026-10-20", 8.0, "candidate", "period that does not fit"),
    (32032816, 8.140323, "Rishi943/tessa", "Rishi943")
    + ("https://github.com/Rishi943/tessa", "2026-11-03", 8.14037, "rejected", "same period"),
    (85651189, 4.068138, "Salinas et al. 2025", "Salinas et al.")
    + ("https://arxiv.org/abs/2502.07542", "2025-02", 4.081, "candidate", "period that differs by 0.3%"),
    (
        85651189,
        4.068138,
        "Martinho & Valizadegan 2025, ExoMiner++ 2.0, Zenodo 17707413",
        "Martinho, Miguel; Valizadegan, Hamed",
    )
    + (
        "https://zenodo.org/records/17707413",
        "2025-12-10",
        4.070846,
        "candidate",
        "same period, other dates",
    ),
    (241173474, 5.570496, "SrihariSr/Stellaris", "SrihariSr")
    + (
        "https://github.com/SrihariSr/Stellaris",
        "2026-06-10",
        5.570427,
        "entry of a data file",
        "same period",
    ),
]


def btjd(t):
    t = pd.to_numeric(t, errors="coerce").astype(float)
    return t.where(t < 2.4e6, t - 2457000)


def tables(q, files=("unofficial", "raw_peaks", "unsorted")):
    """rows with the same period, a harmonic, or without a period but with a date on our transits. q: tic, P, ep"""
    A = []
    for f in files:
        d = pd.read_parquet(f"{L}{f}.parquet", filters=[("tic", "in", set(q.tic.astype(int)))])
        d["kind"], d["link"] = (d.kind, d.link) if f == "unofficial" else ("", "")
        A.append(d[["tic", "P", "T0", "source", "kind", "link"]].assign(table=f))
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


def names(u):
    """who has each signal in a list that somebody chose to publish: one row for each signal and source, its closest entry.
    u: unlisted.csv. The rule is the one of the search, so an entry can be a rejection, or a detection that nobody looked at"""
    q = u.rename(columns={"period_d": "P", "date_btjd": "ep"}).assign(key=u.index)
    m = pd.concat([tables(q, ("unofficial",)), json_files(q).assign(kind="", link="")], ignore_index=True)
    s = pd.read_csv(L + "sources.csv", keep_default_na=False).rename(columns={"name": "reported_by"})
    m = m.merge(
        s, left_on=["source", "link"], right_on=["source", "list_link"], how="left", suffixes=("_list", "")
    )
    assert m.reported_by.notna().all(), "a source without a name"
    m = m.assign(period_d=m.key.map(u.period_d), label=m.kind.map(LABEL), how=m.match.map(MATCH))
    hand = pd.DataFrame(
        BY_HAND,
        columns=["tic", "period_d", "reported_by", "author", "link", "published", "P", "label", "how"],
    )
    m = pd.concat([m, hand], ignore_index=True)
    rank = (
        {k: i for i, k in enumerate([*MATCH.values(), *hand.how.unique()])},
        {k: i for i, k in enumerate(LABEL.values())},
    )
    m = m.assign(a=m.how.map(rank[0]), b=m.label.map(rank[1]), c=m.published.astype(str))
    m = m.sort_values(["tic", "period_d", "a", "b", "c", "reported_by"]).drop_duplicates(
        ["tic", "period_d", "reported_by"]
    )
    m = m.merge(u[["tic", "period_d", "verdict"]], on=["tic", "period_d"], how="left", validate="many_to_one")
    assert m.verdict.notna().all()
    m = m.rename(columns={"P": "their_period_d", "label": "their_label", "how": "match", "match": "code"})
    return m[
        [
            "tic",
            "period_d",
            "verdict",
            "reported_by",
            "author",
            "link",
            "published",
            "their_period_d",
            "their_label",
            "match",
        ]
    ]


def look(q):
    return pd.concat([tables(q), json_files(q)], ignore_index=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["names"]:
        f = paths.RESULTS + "unlisted.csv"
        text = pd.read_csv(f, dtype=str, keep_default_na=False)
        by = names(pd.read_csv(f))
        by.to_csv(paths.RESULTS + "reported_by.csv", index=False, float_format="%.7g")
        n = by.groupby(["tic", "period_d"]).reported_by.agg("; ".join)
        text["reported_by"] = [n.get((int(t), float(p)), "") for t, p in zip(text.tic, text.period_d)]
        text.to_csv(f, index=False)
        print(len(by), "entries,", len(n), "signals,", by.reported_by.nunique(), "sources")
    elif len(sys.argv) > 1:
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
