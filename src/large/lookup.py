"""Is this signal already known? One lookup in the official lists and in everything NASA's own search reported.

    from lookup import lookup
    lookup(307210830, P=3.690)                 # same period, or 1/2, 2, 1/3, 3 times it, on the star and within 2 arcmin
    lookup(307210830, P=3.690, T0=1412.5)      # the same, with the distance dt between T0 and the nearest known transit
    lookup(307210830, T0=1412.5)               # a single transit: the known signals that predict a transit within 0.15 day of T0
    lookup(307210830)                          # everything known on the star itself

Returns a table (pandas), best matches first, empty if nothing is known:
  where      'star' or 'neighbour'; sep: distance in arcsec
  match      how the known period relates to P: 'P', 'P/2' (the known period is half of P), '2P', 'P/3', '3P'; 'epoch' for a single transit;
             'half phase' the same for the second eclipse of an eclipsing binary; 'single' when the known signal is itself a single
             transit (no period); '' in a listing without P and T0. Only with loose=True: 'epoch?' the prediction is too uncertain
             to say, and 'no date' the list gives a period but no date (Gaia, ATLAS, IJspeert): neither can be excluded
  table      'official' (planets, TOI, CTOI, KOI, K2, eclipsing binaries) or 'tce' (NASA's transit search)
  dt, dt_err days between T0 and the nearest predicted transit, and the 1 sigma error of that prediction
  p_chance   probability that a signal of this period falls that close to T0 by chance (dt window over period): do not trust a match
             by epoch when it is large (short periods)
  n_runs     for 'tce': number of NASA runs that found the same signal (one line per signal, the run with the highest SNR is shown)

lookup_many(table) does the same for a table with columns tic, P, T0 (and ra, dec if the star has no 2-minute data).
Test: python3 lookup.py"""

import functools

import paths
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

RATIO = {"P": 1.0, "P/2": 0.5, "2P": 2.0, "P/3": 1 / 3, "3P": 3.0}
SHOW = ["where", "sep", "match", "table", "kind", "name", "disposition", "P", "T0", "depth", "duration_h", "snr", "dt", "dt_err", "p_chance", "n_runs", "tic", "source", "date", "note"]  # fmt: skip


def _xyz(ra, dec):
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


@functools.lru_cache(1)
def _data():
    o = pd.read_parquet(paths.DATA + "lists/official.parquet")
    o = o.assign(table="official", snr=np.nan)
    t = pd.read_parquet(
        paths.DATA + "lists/nasa_signals.parquet",
        columns=[
            "tic",
            "pipe",
            "run",
            "n",
            "P",
            "T0",
            "depth",
            "duration_h",
            "mes",
            "ntr",
            "ntr_expected",
            "eb",
            "toi_match",
            "current",
            "P_err",
            "T0_err",
            "ra",
            "dec",
            "date",
        ],
    )
    t["table"], t["kind"], t["snr"] = "tce", "NASA signal", t.mes
    t["source"] = (
        t["pipe"].map(
            {
                "2min": "SPOC 2-minute search ",
                "ffi": "TESS-SPOC full-frame search ",
                "kepler": "Kepler search ",
            }
        )
        + t.run
    )
    t["name"] = "TCE " + t.run + " #" + t.n.astype(str)
    t["disposition"] = np.where(t.toi_match.notna(), "same period as a TOI", "not vetted")
    t.loc[t.eb == "true", "disposition"] += ", flagged as eclipsing binary"
    t.loc[~t.current.astype(bool), "disposition"] += ", older processing only"
    t["note"] = np.where(t.toi_match.notna(), "TOI-" + t.toi_match.map("{:.2f}".format), "")
    # no error given: a quarter of the transit duration over the number of cycles seen
    bad = ~(t.P_err > 0)
    t.loc[bad, "P_err"] = (
        t.duration_h / 96 / (t.ntr_expected.where(t.ntr_expected > 1, t.ntr) - 1).clip(lower=1)
    )[bad]
    t.loc[~(t.T0_err > 0), "T0_err"] = t.duration_h / 96
    c = [
        "tic",
        "name",
        "P",
        "T0",
        "depth",
        "duration_h",
        "disposition",
        "kind",
        "table",
        "source",
        "date",
        "ra",
        "dec",
        "P_err",
        "T0_err",
        "snr",
        "note",
    ]
    k = pd.concat([o[c], t[c]], ignore_index=True)
    k["tic"] = k.tic.astype("Float64").astype(float).fillna(-1).astype("int64")
    k = k.sort_values("tic", kind="stable").reset_index(drop=True)
    v = {c: k[c].values.astype(float) for c in ("P", "T0", "P_err", "T0_err", "ra", "dec")}
    v["eb"] = ((k.kind == "EB") | k.disposition.str.contains("eclipsing binary")).values
    p = np.flatnonzero(np.isfinite(v["ra"]) & np.isfinite(v["dec"]))
    s = (
        pd.read_parquet(paths.STARS, columns=["tic", "RA_OBJ", "DEC_OBJ"])
        .sort_values("tic")
        .values.astype(float)
    )
    return k, k.tic.values, v, p, cKDTree(_xyz(v["ra"][p], v["dec"][p])), s


def lookup(
    tic, P=None, T0=None, ra=None, dec=None, tol=0.003, radius=120.0, dt_max=0.15, loose=False, all_runs=False
):
    k, tics, v, ipos, tree, stars = _data()
    tic = int(tic)
    P = float(P) if P is not None and np.isfinite(P) and P > 0 else None
    T0 = float(T0) if T0 is not None and np.isfinite(T0) else None
    a, b = np.searchsorted(tics, [tic, tic + 1])
    own = np.arange(a, b)
    if ra is None or dec is None or not (np.isfinite(ra) and np.isfinite(dec)):
        ra = dec = None
        i = np.searchsorted(stars[:, 0], tic)
        q = own[np.isfinite(v["ra"][own])]
        if i < len(stars) and stars[i, 0] == tic:
            ra, dec = stars[i, 1:]
        elif len(q):
            ra, dec = v["ra"][q[0]], v["dec"][q[0]]
    j = own
    if ra is not None and (P or T0 is not None):
        near = ipos[tree.query_ball_point(_xyz([ra], [dec])[0], 2 * np.sin(np.radians(radius / 3600) / 2))]
        j = np.r_[own, near[tics[near] != tic]]
    Pk, Tk, m = v["P"][j], v["T0"][j], len(j)
    match, order, base = np.full(m, "", object), np.zeros(m), Pk.copy()
    keep = np.ones(m, bool)
    if P is not None:
        q = np.array([np.abs(Pk / (P * r) - 1) for r in RATIO.values()]).reshape(len(RATIO), m)
        q = np.where(np.isfinite(q), q, 9)
        i = q.argmin(0)
        keep = q.min(0) < tol
        match, order = np.array(list(RATIO), object)[i], i.astype(float)
        base = Pk / np.maximum(
            np.array(list(RATIO.values()))[i], 1
        )  # known period twice ours: every second transit is a new one
    dt = err = chance = np.full(m, np.nan)
    if T0 is not None:
        per = np.isfinite(base)
        c = np.where(per, base, 1.0)
        n = np.where(per, np.round((T0 - Tk) / c), 0)
        dt = T0 - Tk - np.where(per, n * c, 0)
        cyc = np.where(per, np.abs(T0 - Tk) / np.where(per, Pk, 1), 0)
        et, ep = v["T0_err"][j], v["P_err"][j]
        err = np.sqrt(np.nan_to_num(et) ** 2 + (cyc * np.nan_to_num(ep)) ** 2)
        err[~(et > 0) & ~(ep > 0)] = np.nan  # the source gives no error
        chance = np.where(per, np.minimum(1, 2 * dt_max / c), np.nan)
        if P is None:
            hit = np.abs(dt) < dt_max
            half = np.where(per, np.abs(dt) - c / 2, np.nan)  # distance to the middle between two eclipses
            sec = ~hit & v["eb"][j] & (np.abs(half) < dt_max)
            dt = np.where(sec, half, dt)
            unsure = ~hit & ~sec & (np.abs(dt) < 3 * err)
            nodate = np.isfinite(Pk) & ~np.isfinite(Tk)
            match = np.select(
                [hit & per, hit, sec, unsure, nodate],
                ["epoch", "single", "half phase", "epoch?", "no date"],
                "",
            )
            order = np.select([hit, sec, unsure], [0, 2, 9], 11) + np.nan_to_num(chance)
            keep = hit | sec | (loose & (unsure | nodate))
    j = j[keep]
    if not len(j):
        return pd.DataFrame(columns=SHOW)
    x = k.iloc[j].drop(columns=["ra", "dec", "P_err", "T0_err"])
    if ra is not None and len(j):
        g = np.linalg.norm(_xyz(v["ra"][j], v["dec"][j]) - _xyz([ra], [dec]), axis=1)
        x["sep"] = np.round(np.degrees(2 * np.arcsin(np.clip(g / 2, 0, 1))) * 3600, 1)
    else:
        x["sep"] = np.nan
    # a row without the same TIC number but at the same position (2 arcsec) is the same star under another name
    x["where"] = np.where((x.tic == tic) | (x.sep < 2), "star", "neighbour")
    x["match"], x["dt"], x["dt_err"], x["p_chance"], x["_o"] = (
        match[keep],
        dt[keep],
        err[keep],
        chance[keep],
        order[keep],
    )
    x["n_runs"] = np.where(x.table == "tce", 1.0, np.nan)
    if len(x) and not all_runs:
        # one line for each NASA signal: same star, same kind of match, same period within 0.2 %
        t = x[x.table == "tce"].sort_values("snr", ascending=False)
        g = t.groupby(["tic", "match", np.round(np.log(t.P.where(t.P > 0, 1e-9)) / 0.002)], sort=False)
        t = g.head(1).assign(n_runs=g["P"].transform("size"))
        x = pd.concat([x[x.table != "tce"], t])
    x["_w"], x["_t"] = (x["where"] != "star").astype(int), (x.table == "tce").astype(int)
    return x.sort_values(["_w", "_o", "_t", "sep"])[SHOW].reset_index(drop=True)


def lookup_many(d, **kw):
    """d: columns tic, P, T0 (P may be missing or NaN for single transits), optional ra, dec. Adds the row number of d as 'row'."""
    o = []
    for i, r in enumerate(d.itertuples()):
        x = lookup(
            r.tic,
            getattr(r, "P", None),
            getattr(r, "T0", None),
            getattr(r, "ra", None),
            getattr(r, "dec", None),
            **kw,
        )
        if len(x):
            o.append(x.assign(row=i))
    return pd.concat(o, ignore_index=True) if o else pd.DataFrame(columns=SHOW + ["row"])


def test():
    import time

    t0 = time.time()
    k = _data()[0]
    print(f"loaded {len(k)} known signals in {time.time() - t0:.1f} s")
    # TOI-700 d (TIC 150428135, 37.42 d), a planet, a TOI and a NASA signal
    x = lookup(150428135, P=37.42)
    assert {"planet", "TOI", "NASA signal"} <= set(x.kind[x.match == "P"]), x
    pl = x[(x.kind == "planet")].iloc[0]
    # half and double period are recognised, a period 1 % away is not
    assert "2P" in set(lookup(150428135, P=pl.P / 2).match) and "P/2" in set(
        lookup(150428135, P=pl.P * 2).match
    )
    assert not (lookup(150428135, P=pl.P * 1.01)["where"] == "star").any()
    # a single transit at a predicted date is recognised, half a period away it is not
    e = lookup(150428135, T0=pl["T0"] + 20 * pl.P)
    assert "TOI-700 d" in set(e.name), e
    assert "TOI-700 d" not in set(lookup(150428135, T0=pl["T0"] + 20.5 * pl.P).name)
    # the second eclipse of an eclipsing binary, half a period after the first
    b = k[(k.kind == "EB") & (k.tic > 0) & k.P.between(5, 9) & k.source.str.startswith("TESS-EBs")].iloc[0]
    assert "half phase" in set(lookup(b.tic, T0=b["T0"] + 3.5 * b.P).match)
    # a Gaia binary has a period but no date: silent by default, shown with loose=True
    g = k[k.source.str.startswith("Gaia") & (k.tic > 0) & (k.P > 5)].iloc[0]
    assert "no date" in set(lookup(g.tic, T0=2000.0, loose=True).match) and "no date" not in set(
        lookup(g.tic, T0=2000.0).match
    )
    # a neighbour's eclipses: any eclipsing binary whose period is searched from a star 60 arcsec away
    b = k[(k.kind == "EB") & (k.tic > 0) & k.ra.notna() & k.P.between(3, 5)].iloc[0]
    y = lookup(1, P=b.P, ra=b.ra, dec=b.dec + 60 / 3600)
    assert (y["where"] == "neighbour").any() and b.tic in set(y.tic) and y.sep.max() < 121, y
    assert len(lookup(1, P=b.P, ra=b.ra, dec=b.dec + 300 / 3600).query("tic == @b.tic")) == 0
    # an unknown star gives an empty table with the same columns
    z = lookup(1, P=3.0, ra=10.0, dec=89.9)
    assert len(z) == 0 and list(z.columns) == SHOW
    t0 = time.time()
    q = k[k.kind == "TOI"].iloc[:300]
    m = lookup_many(q[["tic", "P", "T0"]])
    assert m[m.kind == "TOI"].row.nunique() == 300
    print(f"300 lookups in {time.time() - t0:.1f} s; all tests passed")


if __name__ == "__main__":
    test()
