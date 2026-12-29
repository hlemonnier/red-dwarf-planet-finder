"""The small tables behind the numbers of the search around Sun-like stars, from the raw tables in data/large/.

funnel.csv            how many signals are left after each step
unlisted.csv          every signal that is on no official list, with the step that stopped it
unread_listed.csv     the test on unread sectors for 80 signals of the official lists
weak_reappear.csv     the weaker signals (S from 6 to 7) that reappear in unread sectors
recovered_planets.csv the confirmed planets that the search found again
`reported.py names` then adds to unlisted.csv who else reported each signal, and writes reported_by.csv.
usage: tables.py"""

import paths
import numpy as np, pandas as pd

import shape

T = paths.TABLES
CHANCE, GAIN, DEPTH = 1 / 1500, 1.5, 3  # limits of amendment 6
DATE = 0.004  # largest relative difference between two values of the same period

# what a look at each signal gave, for those that reappear in unread sectors: written by hand from the checks
EXAMINED = {
    (263971927, 4.340): ("candidate", ""),
    (610481, 7.767): (
        "candidate",
        "pixels exclude the star 22.5 arcsec away by 14 sigma; rejected before the odds of check 11 were corrected",
    ),
    (408248459, 9.539): ("candidate", "raw peak in jyoush/TESS_Transit_Search"),
    (806647328, 5.891): ("candidate", "raw peak in desenyon/PlanetFinder; two stars 1.8 arcsec apart"),
    (178807399, 5.985): ("candidate, double star", "Gaia DR4 shows a second star 0.81 arcsec away"),
    (32032816, 8.140): (
        "reported by others",
        "Lastovka et al. 2026, with a period of 8.00 d that does not fit",
    ),
    (85651189, 4.068): ("reported by others", "Salinas et al. 2025, 4.081 d; ExoMiner++ 2.0"),
    (138163611, 0.715): ("rejected", "five times shallower in unread sectors: light of a neighbour"),
    (345450874, 0.568): ("rejected", "a neighbour explains the dip as well or better"),
    (148908029, 1.169): ("rejected", "probably a grazing pair of stars"),
    (464620010, 1.049): (
        "rejected",
        "14 +- 20 ppm in the raw light of the unread sectors, against 184 +- 22",
    ),
    (211225423, 0.664): ("rejected", "variable star: the depth changes from 2.8% to 1.7%"),
}

EXAMINED_WEAK = {
    233711812: "check 10: 15 of 1,000 shuffles do as well; check 11: neighbours make the dip with a probability of 0.16. "
    "The quick pixel test puts the dip off the star, but the test that corrects the pointing puts it on the star",
    206487978: "undecided: misses the limit on the gain",
}


def recovered(r):
    """signals after the rules that have the period of a confirmed planet of the same star (CP and KP are the TOI list's words for it)"""
    o = pd.read_parquet(paths.DATA + "lists/official.parquet")
    o = o[(o.P > 0) & o.disposition.isin(["confirmed", "CP", "KP"])]
    m = r.merge(o[["tic", "name", "P"]].rename(columns={"P": "official_period_d"}), on="tic")
    m = m[(m.official_period_d / m.P - 1).abs() < DATE].drop_duplicates("key")
    return m[["tic", "name", "P", "official_period_d", "S"]].rename(columns={"P": "period_d"})


def unread(d, u):
    """adds the test on unread sectors; one star can have two signals"""
    u = u.assign(gain=u.v / u.vmax)
    at = {t: g for t, g in u.groupby("tic")}
    names = dict(un_z="unread_S", un_dep="unread_depth_ppm", un_err="unread_error_ppm", p="unread_p")
    names |= dict(gain="unread_gain", diff="unread_depth_diff_sigma")
    rows = []
    for x in d.itertuples():
        g = at.get(x.tic)
        g = g[(g.P / x.P - 1).abs() < 0.002] if g is not None else []
        rows.append(
            {n: g[k].iloc[-1] for k, n in names.items()} if len(g) else dict.fromkeys(names.values(), np.nan)
        )
    o = pd.DataFrame(rows, index=d.index)
    o[["unread_depth_ppm", "unread_error_ppm"]] *= 1e6
    return pd.concat([d, o], axis=1)


def verdicts(q):
    why = shape.why(q)
    pixels = {
        "no pixels": "not measured in the pixels",
        "not seen": "not seen in the pixels",
        "another star": "another star makes the dip",
        "off the star": "the dip is not on the star",
    }
    out = []
    for x, w in zip(q.itertuples(), why):
        if x.pixr:
            out.append((pixels[x.pixr], ""))
        elif x.shared:
            out.append(("dates shared by many stars", ""))
        elif x.in_tables or x.in_json:
            out.append(("reported by others", "tables" if x.in_tables else "JSON files"))
        elif w:
            out.append(("not the shape of a transit", w))
        elif np.isnan(x.unread_p) or x.unread_error_ppm > 1e4:  # some cut-outs hold no light of the star
            out.append(("unproven", "no unread sector"))
        elif x.unread_p < CHANCE:
            (hit,) = [v for (t, p), v in EXAMINED.items() if t == x.tic and abs(p / x.P - 1) < 0.002]
            out.append(hit)
        else:
            out.append(("unproven", "does not reappear clearly in unread sectors"))
    return pd.DataFrame(out, columns=["verdict", "detail"], index=q.index)


if __name__ == "__main__":
    lc = pd.read_parquet(paths.LIGHT_CURVES, columns=["tic", "sector"])
    stars = pd.read_parquet(paths.STARS, columns=["tic", "dwarf"])
    sun = stars.tic[~stars.dwarf]
    s = pd.read_parquet(T + "signals_s7.parquet")
    r = pd.read_parquet(T + "after_rules.parquet")
    p = recovered(r)
    p.to_csv(paths.RESULTS + "recovered_planets.csv", index=False, float_format="%.7g")

    q = r[r.official == False].merge(pd.read_parquet(T + "reported.parquet"), on="key", how="left")  # noqa: E712
    for k in ("in_tables", "in_json", "in_raw_lists"):
        q[k] = q[k].fillna(False).astype(bool)
    q = unread(q, pd.read_parquet(T + "unread.parquet"))
    q = pd.concat([q, verdicts(q)], axis=1)
    q["depth_ppm"] = q.dep * 1e6
    names = dict(
        P="period_d",
        ep="date_btjd",
        nt="transits",
        nsec="sectors",
        sectors="depth_by_sector",
        rp="radius_earth",
        nasa="in_nasa_search",
    )
    names = dict(tic="tic", **names)
    keep = [*names.values(), "S", "depth_ppm", "in_raw_lists", *[c for c in q if c.startswith("unread_")]]
    q.rename(columns=names).sort_values("S", ascending=False)[[*keep, "verdict", "detail"]].to_csv(
        paths.RESULTS + "unlisted.csv", index=False, float_format="%.7g"
    )
    v = q.verdict.str
    on_star = q[(q.pixr == "") & (q.shared == "")]
    new = on_star[~on_star.in_tables & ~on_star.in_json]
    planet_like = new[new.detail.isin(["too long", "waves", "no baseline"]) == False]  # noqa: E712
    tested = planet_like[planet_like.unread_p.notna() & (planet_like.unread_error_ppm < 1e4)]
    back = tested[tested.unread_p < CHANCE]
    limits = back[(back.unread_gain >= GAIN) & (back.unread_depth_diff_sigma.abs() < DEPTH)]
    left = back[back.verdict.str.startswith("candidate")]
    looked = back[back.verdict.str.startswith("candidate") | back.detail.str.startswith("check")]
    f = [
        (
            len(sun),
            "stars searched",
            f"{int(lc.tic.isin(sun).sum()):,} light curves; {len(stars) - len(sun):,} red dwarfs were read again for sectors 97 and 98",
        ),
        (len(s), "signals with a score of 7 or more", "each star's strongest, then the next ones without it"),
        (
            len(r),
            "pass the automatic rules",
            f"{len(p)} of them are confirmed planets, on {p.tic.nunique()} stars",
        ),
        (len(q), "on no official list", "planets, TOI, CTOI, eclipsing binaries"),
        (len(on_star), "on the right star, from the pixels", "amendment 3"),
        (
            len(new),
            "reported by nobody",
            "papers, Zenodo, GitHub; raw lists that kept every peak do not count",
        ),
        (len(planet_like), "with the shape of a transit", "amendment 5"),
        (len(tested), "with usable sectors that the search never read", ""),
        (len(back), "come back there", "less than 1 wrong phase in 1,500 does as well"),
        (len(limits), "within the limits of that test", "amendment 6"),
        (len(looked), "after a close look at each star", ""),
        (len(left), "after the thirteen checks", "none is a confirmed planet"),
    ]
    f = pd.DataFrame(f, columns=["left", "step", "note"])
    f.to_csv(paths.RESULTS + "funnel.csv", index=False)
    print(f.to_string())
    print(q.groupby(["verdict", "detail"]).size().to_string())

    k = pd.read_parquet(T + "unread_listed.parquet")
    k = unread(k[["tic", "P", "S"]], k).rename(columns={"P": "period_d"})
    k["passes"] = (k.unread_p < CHANCE) & (k.unread_gain >= GAIN) & (k.unread_depth_diff_sigma.abs() < DEPTH)
    k.to_csv(paths.RESULTS + "unread_listed.csv", index=False, float_format="%.6g")
    print(
        len(k),
        "listed,",
        k.unread_p.notna().sum(),
        "with unread sectors,",
        (k.unread_p < CHANCE).sum(),
        "reappear,",
        k.passes.sum(),
        "pass",
    )
    w = pd.read_parquet(T + "unread_weak.parquet")
    print(
        len(w), "weak signals,", w.p.notna().sum(), "with unread sectors,", (w.p < CHANCE).sum(), "reappear"
    )
    h = pd.read_parquet(T + "weak_hits.parquet")
    z = pd.read_parquet(T + "weak_vet.parquet")[["tic", "P", "reason", "why", "pixr"]]
    h = h.merge(z, on=["tic", "P"], how="left").fillna(dict(reason="", why="", pixr=""))
    h["stopped_by"] = np.select(
        [h.on_a_list, h.reason != "", h.why != "", h.pixr != ""],
        ["on a list", h.reason, "shape: " + h.why, "pixels: " + h.pixr],
        "",
    )
    h["stopped_by"] = h.tic.map(EXAMINED_WEAK).fillna(h.stopped_by)
    h = h.rename(columns=dict(P="period_d", un_z="unread_S", gain="unread_gain", ok="passes"))
    h[["tic", "period_d", "S", "nt", "unread_S", "unread_gain", "passes", "on_a_list", "stopped_by"]].to_csv(
        paths.RESULTS + "weak_reappear.csv", index=False, float_format="%.6g"
    )
    print(h.stopped_by.value_counts().to_string())
