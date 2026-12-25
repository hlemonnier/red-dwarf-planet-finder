"""Period, date and size from the 2-minute data plus the unseen sectors measured by photometry.py"""

import paths  # noqa: F401, sets the import path
import timing, unseen, fit, confirm, search_star, vet_all, numpy as np, pandas as pd, concurrent.futures as cf
import builtins

vet_all.data = search_star.download  # the star's light curves from the public bucket
vet_all.clock = search_star.CLOCK.get
fit.range = lambda *a: builtins.range(1, 130) if a == (1, 99) else builtins.range(*a)
NINE = timing.s[timing.s.kind == "nine"]


def one(x):
    U = {r["sector"]: r for r in unseen.load(x, True)}
    confirm.get = lambda tic, k: (0, U[k], 0) if k in U else None
    confirm.matched = lambda r, _, P, ep, D: (r["T"][0], np.nan_to_num(r["A"]), np.nan_to_num(r["B"]))
    return fit.one((int(x.tic), float(x.P), float(x.ep), int(x.d), timing.K.get(x.tic, set()), bool(U)))


def parameters(r):
    """what a table or an upload needs, in the usual units"""
    s = pd.read_parquet("data/targets.parquet").set_index("tic")
    g = pd.read_parquet("data/gaia_sum.parquet").drop_duplicates("tic").set_index("tic")
    u = pd.read_parquet(timing.H + "out/unseen_nine.parquet").set_index("tic")
    o = []
    for t, x in r.iterrows():
        R = float(s.RADIUS[t])
        ar = x.a_au / (0.00465047 * R)
        M = float(np.clip(R, 0.09, 0.65))
        h = np.linspace(-0.12, 0.12, 2001)
        dip = -fit.model(h, x.P, x.rprs, x.b, M, R)
        half = lambda b: np.sqrt(max((1 + x.rprs) ** 2 - b**2, 0)) / ar / np.pi * x.P * 12
        inc = lambda b: np.degrees(np.arccos(b / ar))
        # signal to noise of all the data: the search and the unseen sectors
        snr = np.hypot(u.in_dep[t] / u.in_err[t], 0 if np.isnan(u.un_dep[t]) else u.un_dep[t] / u.un_err[t])
        o.append(
            dict(
                tic=t,
                period_d=x.P,
                period_err_d=x.P_err,
                transit_BJD=x["T0"] + 2457000,
                transit_err_d=x.T0_err,
                depth_ppm=1e6 * dip.max(),
                depth_err_ppm=1e6 * dip.max() / snr,
                duration_h=2 * half(x.b),
                duration_err_h=max(half(x.b_lo) - half(x.b_hi), 0.1),
                inclination_deg=inc(x.b),
                inclination_err_deg=(inc(x.b_lo) - inc(x.b_hi)) / 2,
                impact=x.b,
                impact_err=(x.b_hi - x.b_lo) / 2,
                planet_star_radius_ratio=x.rprs,
                ratio_err=x.rprs * np.sqrt(((x.Rp_lo + x.Rp_hi) / 2 / x.Rp) ** 2 - 0.05**2),
                a_over_star_radius=ar,
                radius_earth=x.Rp,
                radius_err_minus=x.Rp_lo,
                radius_err_plus=x.Rp_hi,
                temperature_K=x.Teq,
                insolation_earth=x.insol,
                semi_major_axis_au=x.a_au,
                star_radius_sun=R,
                star_teff_K=float(s.TEFF[t]),
                tess_mag=float(s.TESSMAG[t]),
                distance_pc=float(g.dist[t]),
                combined_snr=snr,
            )
        )
    return pd.DataFrame(o)


if __name__ == "__main__":
    with cf.ProcessPoolExecutor(3) as ex:
        r = pd.DataFrame(list(ex.map(one, [a for _, a in NINE.iterrows()])))
    r.to_parquet(timing.H + "out/refit.parquet")
    parameters(r.set_index("tic")).to_csv(paths.RESULTS + "parameters.csv", index=False, float_format="%.10g")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(r.round(6).T.to_string())
