"""Score of the injection test: planets found at the threshold where 1% or 5% of the same stars give a false alarm.

A planet is found if the period (or its half or double) agrees within 0.5% and the date within one transit duration.
usage: inject_score.py -> results/large/injection_tests.csv (rates), injection_stars.csv (every star, every method)"""

import glob

import paths
import numpy as np, pandas as pd, fold2

W = np.array(fold2.DUR) * fold2.DT
NAMES = dict(net="network", gp="Gaussian process", med12h="12-hour median", med3d="3-day median")
TESTS = dict(A="any star", B="the fifth of the stars that vary most", C="one single transit")


def match(d):
    r = d.Pf / d.P
    ok = np.any([np.abs(r / m - 1) < 0.005 for m in (0.5, 1, 2)], 0)
    w = np.maximum(W[d.d.fillna(0).astype(int)], 0.04)
    ph = ((d.epf - d.ep + d.P / 2) % d.P - d.P / 2).abs().values
    half = ((d.epf - d.ep + d.P / 4) % (d.P / 2) - d.P / 4).abs().values
    return ok & ((ph < w) | ((np.abs(r - 0.5) < 0.0025).values & (half < w)))


def load(kind, listed):
    """strength of the strongest peak without a planet, and of the peak on the planet, one row per star and method"""
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{paths.DATA}test/{kind}_*.parquet"))])
    periods = {t: g.values for t, g in listed[listed.P > 0].groupby("tic").P}
    out = []
    for m, g in d.groupby("method"):
        z, j = g[g.inj == 0], g[g.inj == 1]
        if kind == "C":
            bad = set(listed.tic)
            hit = ((j.tf - j.ep).abs() < np.maximum(W[j.d.astype(int)], 0.04)).values
        else:  # stars where the method finds a planet that is already known
            old = lambda t, p: any(
                abs(q / (p * k) - 1) < 0.005 for q in periods.get(t, ()) for k in (0.5, 1, 2)
            )
            bad = {t for t, p, s in zip(z.tic, z.Pf, z.S) if s > 6 and old(t, p)}
            hit = match(j)
        o = pd.DataFrame(dict(without=z.groupby("tic").S.max()))
        o = o.join(j.groupby("tic")[["P", "rp", "dep"]].first(), how="inner")
        o["planet"] = j[hit].groupby("tic").S.max().reindex(o.index).fillna(0)
        out.append(o[~o.index.isin(bad)].assign(test=kind, method=m).reset_index())
    return pd.concat(out)


def compare(d, methods, rng, draws=2000):
    """rates on the stars that all methods share, and the lead of the network with its 95% interval"""
    z, j = (d.pivot(index="tic", columns="method", values=k)[methods].dropna() for k in ("without", "planet"))
    z, j = z.to_numpy().T, j.to_numpy().T
    n = z.shape[1]
    k = rng.integers(n, size=(draws, n))
    rows = []
    for fa in (0.01, 0.05):
        limit = np.quantile(z, 1 - fa, axis=1)
        rate = (j > limit[:, None]).mean(1)
        b = np.array([(j[:, q] > np.quantile(z[:, q], 1 - fa, axis=1)[:, None]).mean(1) for q in k])
        for i, m in enumerate(methods):
            r = dict(stars=n, false_alarms=fa, method=NAMES[m], threshold=limit[i], found=rate[i])
            if i:
                lo, hi = np.percentile(b[:, 0] - b[:, i], [2.5, 97.5])
                r.update(network_lead=rate[0] - rate[i], lead_low=lo, lead_high=hi)
            rows.append(r)
    return rows


if __name__ == "__main__":
    listed = pd.read_parquet(paths.DATA + "lists/official.parquet", columns=["tic", "P"]).dropna(subset="tic")
    listed["tic"] = listed.tic.astype("int64")
    rng = np.random.default_rng(5)
    rows, stars = [], []
    for kind, name in TESTS.items():
        d = load(kind, listed)
        stars.append(d)
        fast = ["net", "med12h", "med3d"]
        rows += [dict(test=kind, what=name, **r) for r in compare(d, fast, rng)]
        if "gp" in set(d.method):  # too slow to run on every star
            rows += [dict(test=kind, what=name, **r) for r in compare(d, [*fast, "gp"], rng)]
    r = pd.DataFrame(rows)
    r.to_csv(paths.RESULTS + "injection_tests.csv", index=False, float_format="%.4g")
    print(r.round(3).to_string())
    s = pd.concat(stars).rename(columns=dict(P="period_d", rp="radius_earth", dep="depth"))
    s = s.rename(columns=dict(without="strength_without_planet", planet="strength_of_planet"))
    s["method"] = s.method.map(NAMES)
    s.sort_values(["test", "tic", "method"]).to_csv(
        paths.RESULTS + "injection_stars.csv", index=False, float_format="%.5g"
    )
