"""The tables of the paper, from the result files. Run from the root of the repository: python paper/tables.py"""

import numpy as np, pandas as pd

V = pd.read_csv("results/ruleout/verdicts.csv").set_index("tic")
C = pd.read_csv("results/ruleout/controls.csv")
F = pd.read_csv("results/ruleout/parameters.csv").set_index("tic")
RANK = {"survivor": 0, "unproven": 1, "rejected": 2, "running": 3}
V["mine"] = V.posted_by.isna() | V.posted_by.isin(["", "eumemic"])
V["r"] = V.verdict.map(RANK) + 10 * ~V.mine
V = V.sort_values(["r", "score"], ascending=[True, False])


def err(x, e):
    """12.34(5): value with the error on its last digits"""
    n = max(0, int(np.ceil(-np.log10(e * 1.0001))) + (1 if e / 10 ** np.floor(np.log10(e)) < 2 else 0))
    return f"{x:.{n}f}({round(e * 10**n):d})"


def write(name, rows):
    open(f"paper/{name}.tex", "w").write("\n".join(r + r" \\" for r in rows) + "\n")


rows = []
for t in V[V.mine].index:
    f = F.loc[t]
    rows.append(
        " & ".join(
            [
                str(t),
                f"{f.tess_mag:.2f}",
                f"{f.distance_pc:.1f}",
                f"{f.star_radius_sun:.2f}",
                f"{f.star_teff_K:.0f}",
                err(f.period_d, f.period_err_d),
                err(f.transit_BJD - 2457000, f.transit_err_d),
                f"{f.depth_ppm:.0f}",
                f"${f.radius_earth:.2f}_{{-{f.radius_err_minus:.2f}}}^{{+{f.radius_err_plus:.2f}}}$",
                f"{f.insolation_earth:.1f}",
                V.verdict[t],
            ]
        )
    )
write("candidates", rows)

mark = {
    "pass": "y",
    "fail": r"\textbf{n}",
    "undecided": "?",
    "no data": "--",
    "not tested": "--",
    "running": "...",
}
checks = [c for c in V if c[0].isdigit()]
rows = []
for t in V.index:
    v = V.loc[t]
    p = r"$<0.0005$" if v.unseen_p == 0 else ("--" if np.isnan(v.unseen_p) else f"{v.unseen_p:.2f}")
    s = "--" if np.isnan(v.unseen_snr) else f"{v.unseen_snr:.1f} ({v.unseen_snr_expected:.1f})"
    n = "..." if np.isnan(v.shuffles_as_strong) else f"{v.shuffles_as_strong:.0f}"
    m = (
        "--"
        if np.isnan(v.heaviest_companion_dr4_jupiters)
        else f"{v.heaviest_companion_dr4_jupiters:.{int(v.heaviest_companion_dr4_jupiters < 10)}f}"
    )
    rows.append(
        " & ".join(
            [
                str(t),
                f"{v.score:.1f}",
                s,
                p,
                f"{v.least_excluded_sigma:.1f}",
                f"{v.second_dip_sigma:.1f}",
                m,
                n,
            ]
            + [f"{v.fpp:.2f}", f"{v.nfpp:.3f}"]
            + [mark[v[c]] for c in checks]
            + [v.verdict]
        )
    )
write("checks", rows)

H = pd.read_csv("results/ruleout/hidden.csv").set_index("tic")
rows = []
for t in V.index:
    h, v = H.loc[t], V.loc[t]
    size = np.hypot(h.accel_ra, h.accel_dec)
    size_err = np.hypot(h.accel_ra * h.accel_ra_err, h.accel_dec * h.accel_dec_err) / size
    pull = f"${size:.3f}\\pm{size_err:.3f}$"
    left = 100 * h.star_companions_left
    rows.append(
        " & ".join(
            [
                str(t),
                f"{h.transits:.0f}",
                f"{h.speeds:.0f}" if h.speeds else "--",
                "yes" if h.image else "--",
                pull,
                f"{h.accel_sigma:.1f}",
                f"{left:.0f}\\%",
                f"{v.fpp:.2f}",
                f"{v.fpp_dr4:.3f}",
            ]
        )
    )
write("hidden", rows)

rows = []
name = {
    "3 unseen data": "3. Unseen sectors",
    "4 raw brightness": "4. Raw brightness",
    "5 which star": "5. Which star",
    "6 transit by transit": "6. Transit by transit",
    "7 instrument": "7. Instrument",
    "8 two stars": "8. Two stars",
    "11 odds": "11. Odds",
    "13 companion": "13. Companion",
}
for c, n in name.items():
    q = [C[(C.kind == k) & C[c].isin(["pass", "fail", "undecided"])][c] for k in ("planet", "impostor")]
    q = [f"{(x == 'fail').sum()} of {len(x)}" for x in q]
    rows.append(" & ".join([n] + q))
q = [
    f"{(C[C.kind == k].verdict == 'rejected').sum()} of {(C.kind == k).sum()}" for k in ("planet", "impostor")
]
rows.append(" & ".join([r"\hline Any of them"] + q))
write("controls", rows)
