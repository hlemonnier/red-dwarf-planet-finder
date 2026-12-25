"""Apply the vetting rules to the table of signals. Each rule is named; the first one that fails is the reason given."""

import numpy as np, pandas as pd


def shared(v):
    """same period and same dates on another star of the search: light from one eclipsing pair leaking on several stars, or an instrument effect"""
    S = pd.read_parquet("data/targets.parquet").set_index("tic")
    ra, de = np.radians(v.tic.map(S.RA_OBJ)), np.radians(v.tic.map(S.DEC_OBJ))
    o = []
    P, ep, t = v.P.values, v.ep.values, v.tic.values
    for i in range(len(v)):
        hit = ""
        for m in (0.5, 1, 2):
            k = np.where((np.abs(P / (P[i] * m) - 1) < 3e-4) & (t != t[i]))[0]
            for j in k:
                p = min(P[i], P[j])
                dt = (ep[j] - ep[i] + p / 2) % p - p / 2
                sep = np.degrees(
                    np.arccos(
                        np.clip(
                            np.sin(de.iloc[i]) * np.sin(de.iloc[j])
                            + np.cos(de.iloc[i]) * np.cos(de.iloc[j]) * np.cos(ra.iloc[i] - ra.iloc[j]),
                            -1,
                            1,
                        )
                    )
                )
                if abs(dt) < 0.03 * max(1, p / 3) and (sep < 1.5):
                    hit = f"{t[j]} at {sep * 3600:.0f} arcsec"
        o.append(hit)
    return o


def rules(v):
    v = v.copy()
    v["shared"] = shared(v)
    n = lambda c: pd.to_numeric(v[c], errors="coerce").fillna(0).astype(float)
    R = v.tic.map(pd.read_parquet("data/targets.parquet").set_index("tic").RADIUS)
    v["rpn"] = np.sqrt(n("dep").clip(lower=0)) * R / 0.0091577
    rel = v.sectors.map(
        lambda q: (
            (lambda a: np.std(a) / abs(np.mean(a)) if len(a) > 1 else 0)(
                [float(x.split(":")[1].split("+-")[0]) for x in q.split(",")]
            )
            if isinstance(q, str)
            else 0
        )
    )
    c = [
        ("fewer than 3 transits or one dominates", (n("nt") < 3) | (n("share") > 0.5)),
        ("too deep for a planet", (n("trap") > 0.15) | (v[["rp", "rpn"]].min(axis=1) > 16)),
        (
            "second dip in the orbit: two stars",
            ((n("sec_S") > 6) & (n("sec_dep") > 0.35 * n("dep")))
            | ((n("sec_S") > 5) & (np.abs(n("sec_ph") - 0.5) < 0.05) & (n("sec_dep") > 0.15 * n("dep"))),
        ),
        ("odd and even transits differ: two stars", n("oe_sig") > 4),
        ("follows the rotation of the star", (n("rot") < 0.02) & (n("pw") > 0.1)),
        ("too long for this orbit", n("T14") > 2 * n("Tmax") + 0.7),
        ("depth changes between sectors", (n("sect_chi") > 4) & (rel > 0.25)),
        ("not seen by the classical searches", np.maximum(n("S_med"), n("S_gp") if "S_gp" in v else 0) < 4.5),
    ]
    v["reason"] = ""
    for name, b in c:
        v.loc[(v.reason == "") & b.fillna(False), "reason"] = name
    return v
