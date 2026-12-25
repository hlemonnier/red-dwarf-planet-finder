"""Are the dates of ephemeris.py right, and are their errors honest?

date_test.py known       the 24 known planets of the controls, against the dates published for them (NASA Exoplanet Archive)
date_test.py simulated   48 planets like each survivor, hidden at random dates in the light curves of the same star, away from the real dips

Writes results/ruleout/dates_known.csv and dates_simulated.csv, in minutes. Set OMP_NUM_THREADS=1."""

import concurrent.futures as cf
import io
import sys

import paths  # sets the import path
import numpy as np, pandas as pd, requests

import ephemeris, fit, fold, refit, timing

ARCHIVE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
SURVIVORS = (155565608, 34518642, 220473814)
DAY = 1440
IN_2027 = 4385  # BTJD


def star(x):
    """duration of the dip, mass and radius of the star"""
    return fold.DUR[int(x.d)] * fold.DT, float(np.clip(x.RADIUS, 0.09, 0.65)), float(x.RADIUS)


def published():
    q = (
        "select tic_id,pl_name,pl_orbper,pl_orbpererr1,pl_tranmid,pl_tranmiderr1 from ps "
        "where tran_flag=1 and st_teff<4100 and pl_orbpererr1>0 and pl_tranmiderr1>0 and pl_tranmiderr1<0.02"
    )
    r = requests.get(ARCHIVE, params=dict(query=q, format="csv"), timeout=120)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text)).dropna(subset="tic_id")
    return d.assign(tic=d.tic_id.str[4:].astype(int), T=d.pl_tranmid - 2457000)


def known(a):
    """our date minus the published one, which is carried forward to the middle of our data"""
    x, p = a
    p = p[(p.tic == x.tic) & ((p.pl_orbper / x.P - 1).abs() < 0.002)]
    if not len(p):
        return None
    m = ephemeris.measure(ephemeris.two_minute(int(x.tic)), x.P, x.ep, *star(x))
    n = np.round((m["T0"] - p["T"]) / p.pl_orbper)
    e = np.hypot(p.pl_tranmiderr1, n * p.pl_orbpererr1)
    i = e.idxmin()  # the most precise source at that date
    return dict(
        tic=int(x.tic),
        planet=p.pl_name[i],
        period_d=x.P,
        transits=m["transits"],
        difference=(m["T0"] - p["T"][i] - n[i] * p.pl_orbper[i]) * DAY,
        error=m["T0_err"] * DAY,
        published_error=e[i] * DAY,
    )


def simulated(a):
    x, seed = a
    rng = np.random.default_rng(seed)
    f = pd.read_csv(paths.RESULTS + "parameters.csv").set_index("tic").loc[x.tic]
    D, M, R = star(x)
    P, T = f.period_d, f.transit_BJD - 2457000
    true = T + rng.uniform(2 * D + 0.1, P - 2 * D - 0.1)
    s = []
    for t, y, exp in simulated.data.setdefault(x.tic, ephemeris.two_minute(int(x.tic)) + refit.new(x)):
        y = y + (np.median(y) < 0.5)  # brightness around 1
        h = (t - true + P / 2) % P - P / 2
        k = np.abs(h) < 0.2
        dip = np.zeros(len(t))
        dip[k] = fit.model(h[k], P, f.planet_star_radius_ratio, f.impact, M, R, exp=exp)
        free = np.abs((t - T + P / 2) % P - P / 2) > 0.6 * D
        s.append((t[free], (y * (1 + dip))[free], exp))
    m = ephemeris.measure(s, P, true + rng.uniform(-6, 6) / DAY, D, M, R, draws=200)
    late = lambda n: (m["T0"] + n * m["P"] - true - (n + np.round((m["T0"] - true) / P)) * P) * DAY
    n = np.round((IN_2027 - m["T0"]) / P)
    return dict(
        tic=int(x.tic),
        difference=late(0),
        error=m["T0_err"] * DAY,
        difference_2027=late(n),
        error_2027=np.hypot(m["T0_err"], n * m["P_err"]) * DAY,
        snr=m["snr"],
    )


simulated.data = {}

if __name__ == "__main__":
    s = timing.s
    if sys.argv[1] == "known":
        p = published()
        work, jobs = known, [(x, p) for _, x in s[s.kind == "planet"].iterrows()]
    else:
        n = s[(s.kind == "nine") & s.tic.isin(SURVIVORS)]
        work, jobs = simulated, [(x, k) for _, x in n.iterrows() for k in range(48)]
    with cf.ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame([r for r in ex.map(work, jobs, chunksize=1 if work is known else 12) if r])
    d.to_csv(f"{paths.RESULTS}dates_{sys.argv[1]}.csv", index=False, float_format="%.5g")
    e = np.hypot(d.error, d.published_error) if work is known else d.error
    print(
        d.round(2).to_string()
        if work is known
        else d.groupby("tic").agg(["median", "std"]).round(2).T.to_string()
    )
    print(
        f"{len(d)} dates, {(d.difference.abs() < e).mean():.0%} within 1 sigma, {(d.difference.abs() < 2 * e).mean():.0%} within 2"
    )
