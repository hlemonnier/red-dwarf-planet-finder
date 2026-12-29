"""The 22 signals on no official list: size, orbit, checks, and what other people had already reported (checked on 2026-12-25).
Writes results/candidates_22.csv."""

import numpy as np, pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time

# who reported the same period on the same star before 2026-12-25, as far as the sources read show, the first ones only
# (looked up again on 2026-12-29 in the wider lists of src/large/reported.py)
PUBLISHED = {
    417732194: "Santhanalakshmi Ganesan, Zenodo 23651748 (Oct 2026)",
    402339417: "GitHub eumemic/exoplanets (Oct 2026); Hoyer, Zenodo 25055686 (Dec 2026)",
    409529230: "Lafarga et al., RAVEN table (2026); Benoit, Zenodo 24285345 (Nov 2026)",
    366760231: "Park, Zenodo 23586757 (Oct 2026) and 24268631 (Nov 2026)",
    32090046: "Mukesh, Zenodo 23858324 (Nov 2026)",
    149927512: "ExoMiner++ 2.0 (Dec 2025); Gillis et al., arXiv 2602.23364 (Feb 2026)",
    355815567: "GitHub eumemic/exoplanets (Oct 2026); Claybrook, Zenodo 24733521 (Dec 2026)",
    88756273: 'GitHub Comdex4/tess-transit-hunter, "weak lead" (2026)',
    61710094: "ExoMiner++ 2.0 (Dec 2025); Park, GitHub Sarang0218 (Oct 2026); Mukesh, Zenodo 23858324 (Nov 2026); ExoFOP (Dec 2026)",
    322705950: "ExoMiner++ 2.0 (Dec 2025); ExoFOP (Dec 2026)",
    # found while vetting the nine signals
    257433294: "GitHub eumemic/exoplanets (Oct 2026)",
    239585318: "GitHub eumemic/exoplanets (Oct 2026)",
    257484286: "GitHub eumemic/exoplanets (Oct 2026)",
    198412174: "ExoMiner++ 2.0 (Dec 2025); GitHub Aidenn8/tess-planet-search (Oct 2026)",
    309155144: "ExoMiner++ 2.0 (Dec 2025); GitHub colindm/exofinder and Claybrook, Zenodo 24733521 (Dec 2026)",
}
TWO = {
    96202086: "ExoMiner++ 2.0 (Dec 2025); Reckling, Zenodo 24281869 (Nov 2026)"
}  # two signals on this star: only the one of 0.63 day was reported
NOW = 4400.5  # BTJD of 2026-12-26 0 h
STATUS = [
    "reported as a candidate in no source checked",
    "in NASA search results, not an official candidate",
    "reported by others",
]


# detected by others and set aside, so not reported as a candidate
SET_ASIDE = dict.fromkeys([220473814, 155565608, 34518642], "GitHub eumemic/exoplanets, set aside (Oct 2026)")


def seen(t, ra, dec):
    """when the Earth sees what happens at BTJD t (dates at the centre of mass of the solar system, up to 8 minutes apart), in UTC"""
    t = Time(t + 2457000, format="jd", scale="tdb")
    earth = get_body_barycentric("earth", t).xyz.to_value(u.lyr)
    star = SkyCoord(ra, dec, unit="deg").cartesian.xyz.value
    return (t - star @ earth * u.yr).utc.strftime("%Y-%m-%d %H:%M")


def table():
    f = pd.read_parquet("data/fit.parquet")
    s = pd.read_parquet("data/targets.parquet").set_index("tic")
    g = pd.read_parquet("data/gaia_sum.parquet").drop_duplicates("tic").set_index("tic")
    new = pd.read_csv("results/ruleout/parameters.csv").set_index("tic")
    out = []
    for x in pd.read_parquet("data/unlisted.parquet").itertuples():
        q = f[(f.tic == x.tic) & (abs(f.P0 / x.P - 1) < 0.01)].iloc[0]
        if x.tic in new.index and abs(new.period_d[x.tic] / x.P - 1) < 0.01:
            n = new.loc[x.tic]  # the nine signals were fitted again with the photometry of the unseen sectors
            q = pd.Series(
                dict(
                    P=n.period_d,
                    P_err=n.period_err_d,
                    T0=n.transit_BJD - 2457000,
                    T0_err=n.transit_err_d,
                    Rp=n.radius_earth,
                    Rp_lo=n.radius_err_minus,
                    Rp_hi=n.radius_err_plus,
                    insol=n.insolation_earth,
                )
            )
        ref = PUBLISHED.get(x.tic, "") or (TWO.get(x.tic, "") if x.P < 1 else "")
        k = 2 if ref else 1 if "nasa" in x.grp else 0
        t = q["T0"] + np.ceil((NOW - q["T0"]) / q.P) * q.P
        out.append(
            {
                "tic": x.tic,
                "status": STATUS[k],
                "reported_in": ref or SET_ASIDE.get(x.tic, ""),
                "period_d": round(q.P, 6),
                "period_err_d": round(q.P_err, 6),
                "transit_BJD": round(q["T0"] + 2457000, 4),
                "transit_err_d": round(q.T0_err, 4),
                "radius_earth": round(q.Rp, 2),
                "radius_err_minus": round(q.Rp_lo, 2),
                "radius_err_plus": round(q.Rp_hi, 2),
                "depth_ppm": round(x.ppm),
                "n_transits": x.nt,
                "insolation_earth": round(q.insol, 1),
                "distance_pc": round(g.dist[x.tic], 1),
                "tess_mag": round(s.TESSMAG[x.tic], 2),
                "star_teff_K": s.TEFF[x.tic],
                "star_radius_sun": round(s.RADIUS[x.tic], 3),
                "gaia_ruwe": round(g.ruwe[x.tic], 2),
                "score_network": round(x.score, 2),
                "score_gaussian_process": round(x.S_gp, 2),
                "score_median": round(x.S_med, 2),
                "unseen_data_p_(0_means_below_0.001)": x.new_p,
                "unseen_data_snr": round(x.new_S, 1),
                "unseen_data_snr_expected": round(x.exp_S, 1),
                "next_transit_utc": seen(t, s.RA_OBJ[x.tic], s.DEC_OBJ[x.tic]),
                "tier": x.tier,
            }
        )
    d = pd.DataFrame(out)
    d["o"] = d.status.map(STATUS.index)
    return d.sort_values(["o", "tier", "score_network"], ascending=[True, True, False]).drop(
        columns=["o", "tier"]
    )


if __name__ == "__main__":
    d = table()
    d.to_csv("results/candidates_22.csv", index=False)
    print(d.status.value_counts().to_string())
