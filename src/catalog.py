"""Cross-match with the official lists: TESS candidates (TOI), community candidates (CTOI), confirmed planets, eclipsing binaries.
The period may be the listed one, or half, twice, a third or three times it. Stars within 2 arcmin are searched as well.
Writes data/match.parquet for the signals of data/tiers.parquet. The lists go in data/cat/: toi.csv and ctoi.csv (ExoFOP),
ps.csv (NASA Exoplanet Archive) and eb.csv (TESS eclipsing binary catalogue)."""

import numpy as np, pandas as pd


def deg(c, h):
    """sexagesimal or decimal text to degrees"""

    def f(v):
        v = str(v)
        if ":" not in v:
            return float(v) if v not in ("nan", "") else np.nan
        a = [float(z) for z in v.lstrip("+-").split(":")]
        q = a[0] + a[1] / 60 + a[2] / 3600
        return (-q if v.startswith("-") else q) * (15 if h else 1)

    return c.map(f)


def load(d="data/cat/"):
    t = pd.read_csv(d + "toi.csv")
    t = pd.DataFrame(
        dict(
            tic=t["TIC ID"],
            name="TOI-" + t.TOI.astype(str),
            P=t["Period (days)"],
            ra=deg(t.RA, 1),
            dec=deg(t.Dec, 0),
            disp=t["TFOPWG Disposition"].fillna(""),
            src=t.Source,
            date=t["Date TOI Alerted (UTC)"],
            kind="TOI",
        )
    )
    c = pd.read_csv(d + "ctoi.csv")
    c = pd.DataFrame(
        dict(
            tic=c["TIC ID"],
            name="CTOI " + c.CTOI.astype(str),
            P=c["Period (days)"],
            ra=deg(c.RA, 1),
            dec=deg(c.Dec, 0),
            disp=c["User Disposition"].fillna(""),
            src=c["User"] if "User" in c else "",
            date=c["CTOI lastmod"] if "CTOI lastmod" in c else "",
            kind="CTOI",
            note=c["Notes"] if "Notes" in c else "",
        )
    )
    p = pd.read_csv(d + "ps.csv")
    p["tic"] = pd.to_numeric(p.tic_id.astype(str).str.replace("TIC ", ""), errors="coerce")
    p = pd.DataFrame(
        dict(
            tic=p.tic,
            name=p.pl_name,
            P=p.pl_orbper,
            ra=p["ra"] if "ra" in p else np.nan,
            dec=p["dec"] if "dec" in p else np.nan,
            disp="confirmed",
            src=p.disc_facility,
            date=p.disc_year,
            kind="planet",
        )
    )
    e = pd.read_csv(d + "eb.csv", comment="#")
    e = pd.DataFrame(
        dict(
            tic=pd.to_numeric(e.tess_id, errors="coerce"),
            name="EB catalogue",
            P=pd.to_numeric(e.period, errors="coerce"),
            ra=pd.to_numeric(e.ra, errors="coerce"),
            dec=pd.to_numeric(e.dec, errors="coerce"),
            disp="eclipsing binary",
            src="Prsa 2022",
            kind="EB",
        )
    )
    x = pd.concat([t, c, p, e], ignore_index=True)
    x["tic"] = pd.to_numeric(x.tic, errors="coerce")
    return x


def same(P, q):
    q = np.asarray(pd.to_numeric(q, errors="coerce"), float)
    return np.min([np.abs(q * m / P - 1) for m in (1, 0.5, 2, 1 / 3, 3)], 0) < 0.003


def match(v, x=None):
    x = load() if x is None else x
    S = pd.read_parquet("data/targets.parquet").set_index("tic")
    o = []
    ra, de = x.ra.astype(float).values, x.dec.astype(float).values
    for r in v.itertuples():
        a = x[x.tic == r.tic]
        b = a[same(r.P, a.P)] if len(a) else a
        s = S.loc[r.tic]
        near = np.hypot((ra - s.RA_OBJ) * np.cos(np.radians(s.DEC_OBJ)), de - s.DEC_OBJ) < 120 / 3600.0
        n = x[near & (x.tic != r.tic)]
        n = n[same(r.P, n.P)] if len(n) else n
        o.append(
            dict(
                tic=r.tic,
                P=r.P,
                listed=", ".join(f"{k.name} ({k.disp})" for k in b.itertuples()),
                other=", ".join(f"{k.name} P={k.P} ({k.disp})" for k in a.drop(b.index).itertuples()),
                near=", ".join(f"{k.name} on TIC {k.tic:.0f}" for k in n.itertuples()),
            )
        )
    return pd.DataFrame(o)


if __name__ == "__main__":
    m = match(pd.read_parquet("data/tiers.parquet"))
    print(
        len(m), "signals,", (m.listed != "").sum(), "listed,", (m.near != "").sum(), "listed on a neighbour"
    )
    m.to_parquet("data/match.parquet")
