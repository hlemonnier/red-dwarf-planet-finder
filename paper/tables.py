"""The tables of the paper, from the result files. Run from the root of the repository: python paper/tables.py"""

import numpy as np, pandas as pd

RANK = {"survivor": 0, "unproven": 1, "rejected": 2, "running": 3}
FOLDERS = {"red": "results/ruleout/", "fgk": "results/ruleout_large/"}


def key(tic, period):
    return f"{tic}_{period:.2f}"


def load(folder):
    """the verdicts, the fitted planets and the hidden companions of one search; survivors first, signals that others reported last"""
    v, f, h = (pd.read_csv(folder + n + ".csv") for n in ("verdicts", "parameters", "hidden"))
    v.index = [key(t, p) for t, p in zip(v.tic, v.period_d)]
    f.index = [key(t, p) for t, p in zip(f.tic, f.period_d)]
    v["mine"] = ~v.posted_as_candidate
    v["r"] = v.verdict.map(RANK) + 10 * v.posted_as_candidate
    return v.sort_values(["r", "score"], ascending=[True, False]), f, h.set_index("tic")


DATA = {k: load(f) for k, f in FOLDERS.items()}
C = {k: pd.read_csv(f + "controls.csv") for k, f in FOLDERS.items()}


def label(v):
    """a star with several signals needs the period"""
    return f"{v.tic:.0f}" + (f" ({v.period_d:.2f}~d)" if v.tic == 806647328 else "")


def err(x, e):
    """12.34(5): value with the error on its last digits"""
    n = max(0, int(np.ceil(-np.log10(e * 1.0001))) + (1 if e / 10 ** np.floor(np.log10(e)) < 2 else 0))
    return f"{x:.{n}f}({round(e * 10**n):d})"


def write(name, rows):
    open(f"paper/{name}.tex", "w").write("\n".join(r + r" \\" for r in rows) + "\n")


rows = []
for V, F, _ in DATA.values():
    for t in V[V.mine].index:
        f = F.loc[t]
        rows.append(
            " & ".join(
                [
                    f"{f.tic:.0f}",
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
rows = []
for V, _, _ in DATA.values():
    checks = [c for c in V if c[0].isdigit()]
    for n, t in enumerate(V.index):
        v = V.loc[t]
        p = r"$<0.0005$" if v.unseen_p == 0 else ("--" if np.isnan(v.unseen_p) else f"{v.unseen_p:.2f}")
        s = "--" if np.isnan(v.unseen_snr) else f"{v.unseen_snr:.1f} ({v.unseen_snr_expected:.1f})"
        done = "shuffles_as_strong" in v and not np.isnan(v.shuffles_as_strong)
        m = v.heaviest_companion_dr4_jupiters
        rows.append(
            (r"\hline " if n == 0 and rows else "")
            + " & ".join(
                [
                    label(v),
                    f"{v.score:.1f}",
                    s,
                    p,
                    f"{v.least_excluded_sigma:.1f}",
                    f"{v.second_dip_sigma:.1f}",
                    "--" if np.isnan(m) else f"{m:.{int(m < 10)}f}",
                    f"{v.shuffles_as_strong:.0f}" if done else "--",
                ]
                + [f"{v.fpp:.2f}", f"{v.nfpp:.3f}"]
                + [mark[v[c]] for c in checks]
                + [v.verdict]
            )
        )
write("checks", rows)

rows = []
for V, _, H in DATA.values():
    for n, t in enumerate(V.drop_duplicates("tic").index):
        v = V.loc[t]
        h = H.loc[v.tic]
        size = np.hypot(h.accel_ra, h.accel_dec)
        size_err = np.hypot(h.accel_ra * h.accel_ra_err, h.accel_dec * h.accel_dec_err) / size
        rows.append(
            (r"\hline " if n == 0 and rows else "")
            + " & ".join(
                [
                    f"{v.tic:.0f}",
                    f"{h.transits:.0f}",
                    f"{h.speeds:.0f}" if h.speeds else "--",
                    "yes" if h.image else "--",
                    f"${size:.3f}\\pm{size_err:.3f}$",
                    f"{h.accel_sigma:.1f}",
                    f"{100 * h.star_companions_left:.0f}\\%",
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
groups = [(c, k) for c in C.values() for k in ("planet", "impostor")]
for c, n in name.items():
    q = [d[(d.kind == k) & d[c].isin(["pass", "fail", "undecided"])][c] for d, k in groups]
    rows.append(" & ".join([n] + [f"{(x == 'fail').sum()} of {len(x)}" if len(x) else "--" for x in q]))
q = [d[d.kind == k].verdict for d, k in groups]
rows.append(" & ".join([r"\hline Any of them"] + [f"{(x == 'rejected').sum()} of {len(x)}" for x in q]))
write("controls", rows)

d = pd.read_csv("results/large/funnel.csv")
d = d[~d.step.isin(["light curves", "of these, confirmed planets"])]
steps = d.step.str.replace("with S of 7 or more", "with a score of 7 or more")
write("funnel", [f"{n:,}".replace(",", r"\,") + f" & {text}" for n, text in zip(d.number, steps)])
