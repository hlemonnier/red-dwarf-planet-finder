"""Checks 12 and 13, with two archives: Gaia DR4 (epoch photometry and epoch speeds, gea.esac.esa.int) and ZTF (irsa.ipac.caltech.edu).

12: do the neighbours that the pixels do not exclude dim at the predicted dates?
13: does the speed of the target follow the period, and does Gaia list a companion?"""

import io, os, pickle, sys, time
import paths
import numpy as np, pandas as pd, requests, stars

D = paths.WORK + "dr4/"
G_SUN = 2.959122e-4  # G in au^3 / (solar mass day^2)
AU_KMS = 1731.4568  # au/day in km/s
JUPITER = 9.5458e-4  # in solar masses
os.makedirs(D, exist_ok=True)


def ask(url, **data):
    """the archive is often overloaded: try again, more and more slowly"""
    for i in range(25):
        try:
            r = requests.post("https://gea.esac.esa.int/" + url, data=data, timeout=120)
            if r.status_code == 200 and r.text[:1] != "<":
                return r.text
        except requests.RequestException:
            pass
        time.sleep(min(60, 6 + 5 * i))
    raise RuntimeError("Gaia archive: no answer")


def query(adql):
    return pd.read_csv(
        io.StringIO(ask("tap-server/tap/sync", REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=adql))
    )


def epochs(source, kind):
    p = f"{D}{kind}_{source}.csv"
    if not os.path.exists(p):
        t = ask(
            "data-server/data",
            RETRIEVAL_TYPE=kind,
            ID=f"Gaia DR4 {source}",
            FORMAT="csv",
            DATA_STRUCTURE="DATAMODEL_STANDARD",
            RELEASE="Gaia DR4",
        )
        open(p, "w").write(t)
    return pd.read_csv(p)


def ztf(source, ra, dec):
    p = f"{D}ztf_{source}.csv"
    if not os.path.exists(p):
        r = requests.get(
            "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves",
            params=dict(POS=f"CIRCLE {ra} {dec} {1.5 / 3600:.6f}", FORMAT="CSV", BAD_CATFLAGS_MASK=32768),
            timeout=300,
        )
        r.raise_for_status()
        open(p, "w").write(r.text)
    return pd.read_csv(p)


def sources():
    """Gaia DR3 numbers of the targets, and of the neighbours that check 5 leaves possible, matched to DR4"""
    p = D + "sources.parquet"
    if os.path.exists(p):
        return pd.read_parquet(p)
    import starpix

    rows = []
    left = pickle.load(open(paths.WORK + f"out/star_{paths.NEW}.pkl", "rb"))
    for x in pd.read_parquet(paths.SIGNALS).itertuples():
        rows.append(
            (x.tic, x.P, x.kind, "target", int(starpix.gaia(x.tic, 2016.0).source_id.iloc[0]), 0.0, 0.0)
        )
        if x.kind == paths.NEW:
            c = left[paths.name(x.tic, x.P)]
            for r in c[(c.need < 1.5) & (c.z_star < 3)].itertuples():
                rows.append((x.tic, x.P, x.kind, "neighbour", int(r.gaia), r.sep, r.need))
    d = pd.DataFrame(rows, columns="tic P kind role dr3 sep need".split())
    m = query(
        "SELECT source_id, dr3_source_id FROM gaiadr4.dr3_neighbourhood WHERE probable_match='true' AND dr3_source_id IN "
        f"({','.join(map(str, d.dr3.unique()))})"
    )
    d = d.merge(m, left_on="dr3", right_on="dr3_source_id", how="left")
    d["source_id"] = d.source_id.fillna(d.dr3).astype("int64")  # numbers that did not change
    s = query(
        "SELECT source_id, ra, dec, phot_g_mean_mag, ruwe, radial_velocity, rv_nb_transits, fraction_double_lined, "
        "ipd_frac_multi_peak, phot_variable_flag, astrometric_params FROM gaiadr4.gaia_source WHERE source_id IN "
        f"({','.join(map(str, d.source_id.unique()))})"
    )
    d = d.merge(s, on="source_id", how="left").drop(columns="dr3_source_id")
    d.to_parquet(p)
    return d


# Gaia's own lists of double stars, eclipses, transits and planets, with their period where they give one
TABLES = dict(
    nss_two_body_orbit="period",
    nss_multiple_orbits="period",
    rvs_two_body_orbit="period",
    vari_eclipsing_binary="1/frequency",
    vari_planetary_transit="transit_period",
    vari_compact_companion="period",
    nss_acceleration_astro="NULL",
    nss_non_linear_spectro="NULL",
    nss_resolved_pair="NULL",
    gaia_exoplanet_candidates="NULL",
)


def listed(d):
    """the lists in which a target appears, and the new stars of DR4 within 2 arcsec of a target"""
    p = D + "listed.csv"
    if not os.path.exists(p):
        ids = ",".join(map(str, d.source_id.unique()))
        q = []
        for t, period in TABLES.items():
            column = "" if period == "NULL" else f", {period} AS period"
            q.append(
                query(f"SELECT source_id{column} FROM gaiadr4.{t} WHERE source_id IN ({ids})").assign(table=t)
            )
        near = " OR ".join(
            f"1=CONTAINS(POINT(ra, dec), CIRCLE({r.ra}, {r.dec}, {2 / 3600}))"
            for r in d.drop_duplicates("tic").itertuples()
        )
        n = query(f"SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr4.gaia_source WHERE {near}")
        q.append(n[~n.source_id.isin(d.source_id)].assign(table="within 2 arcsec"))
        pd.concat(q).to_csv(p, index=False)
    return pd.read_csv(p)


def neighbour(r, f):
    """measurements of a neighbour during the predicted transits, in units of its normal brightness"""
    g = epochs(r.source_id, "EPOCH_PHOTOMETRY")
    g = g[np.isfinite(g.g_flux)]
    q = [
        pd.DataFrame(
            dict(t=g.g_obs_time + 2455197.5, y=g.g_flux, e=g.g_flux_error, set="Gaia", clean=g.g_n_obs >= 7)
        )
    ]
    if r.dec > -31 and len(z := ztf(r.source_id, r.ra, r.dec)):
        y = 10 ** (-0.4 * z.mag)
        part = [f"ZTF {a} {b}" for a, b in zip(z.filtercode, z.oid)]
        q.append(pd.DataFrame(dict(t=z.hjd, y=y, e=0.921 * z.magerr * y, set=part, clean=z.catflags == 0)))
    d = pd.concat(q)
    n = np.round((d.t - f.transit_BJD) / f.period_d)
    d["h"] = 24 * (d.t - f.transit_BJD - n * f.period_d)
    d = d.reset_index(drop=True)
    for part in d.set.unique():
        k = d.set == part
        m = d.y[k].median()
        d.loc[k, "e"] = d.e[k] / m
        d.loc[k, "y"] = d.y[k] / m
        z = (d.y[k] - 1) / d.e[k]
        d.loc[k, "e"] *= max(1, 1.4826 * np.median(np.abs(z)))  # real scatter
    core = d[(d.h.abs() < f.duration_h / 4) & d.clean]
    o = dict(
        tic=r.tic, P=r.P, neighbour=r.source_id, sep_arcsec=r.sep, eclipse_needed=r.need, measurements=len(d)
    )
    o.update(during_transit=len(core), faintest=d.y[d.clean].min())
    if len(core):
        w = core.e**-2.0
        m, s = (core.y * w).sum() / w.sum(), w.sum() ** -0.5
        s = np.hypot(s, r.need * f.depth_err_ppm / f.depth_ppm)
        o.update(brightness=m, error=s, eclipse_excluded_sigma=(m - (1 - r.need)) / s, dims_sigma=(1 - m) / s)
        bad = 1 - m > r.need / 2 and o["dims_sigma"] > 3
        o["12 neighbours"] = "fail" if bad else "cleared" if o["eclipse_excluded_sigma"] > 3 else "possible"
    else:
        o["12 neighbours"] = "possible"
    return o, d


def speed(K, P, M):
    """mass in Jupiters of a companion on a circular orbit seen edge-on that moves a star of mass M by K km/s"""
    m = np.logspace(-5, 1, 4000)
    k = (2 * np.pi * G_SUN / P) ** (1 / 3) * m / (M + m) ** (2 / 3) * AU_KMS
    return np.interp(K, k, m) / JUPITER


def wave(t, v, e, P, t0=None):
    """least squares of a circular orbit, with the date of the transit known or not; errors scaled to the real scatter"""
    a = 2 * np.pi * (t - (t0 or t.mean())) / P
    X = np.stack([np.ones_like(t), -np.sin(a)] + ([] if t0 else [np.cos(a)]), 1)
    for _ in range(6):
        C = np.linalg.inv((X.T / e**2) @ X)
        x = C @ (X.T / e**2) @ v
        r = v - X @ x
        c = (r**2 / e**2).sum() / (len(t) - X.shape[1])
        if c <= 1:
            break
        e = e * np.sqrt(c)
    return x, C, ((v - np.average(v, weights=e**-2.0)) ** 2 / e**2).sum() - (r**2 / e**2).sum()


def target(r, s, found):
    """check 13 for one star: r is its line in sources(), s the signal, found the table of listed()"""
    o = dict(
        signal=paths.name(r.tic, r.P),
        kind=r.kind,
        tic=r.tic,
        P=r.P,
        dr4=r.source_id,
        ruwe=r.ruwe,
        double_lined=r.fraction_double_lined,
    )
    d = epochs(r.source_id, "EPOCH_PARAMETERS_RVS_SINGLE")
    d = d[(d.rv_invalid_reason == 0) & np.isfinite(d.radial_velocity)] if len(d) else d
    o.update(speeds=len(d))
    own = found[found.source_id == r.source_id]
    ratio = own.period / r.P
    same = (ratio - 1).abs().lt(0.01) | (ratio - 2).abs().lt(0.02)
    o["gaia_lists"] = " ".join(own.table)
    o["13 companion"] = "fail" if same.any() else "not tested"
    if len(d) < 8:
        return o
    M = stars.mass(s)
    t, v, e = (d[k].to_numpy(float) for k in ("obs_time_rv", "radial_velocity", "radial_velocity_error"))
    t = t + 2455197.5 - 2457000
    x, C, _ = wave(t, v, e, r.P, s.ep)
    K, sK = x[1], C[1, 1] ** 0.5
    _, _, twice = wave(t, v, e, 2 * r.P)
    o.update(
        median_error_km_s=np.median(e),
        scatter_km_s=1.4826 * np.median(np.abs(v - np.median(v))),
        K_km_s=K,
        K_err=sK,
        K_sigma=K / sK,
        companion_jupiters=speed(max(K, 0), r.P, M),
        heaviest_jupiters=speed(max(K, 0) + 3 * sK, r.P, M),
        twice_period_sigma=np.sqrt(max(twice, 0)),
    )
    heavy = K / sK > 4 and o["companion_jupiters"] > 13
    if o["13 companion"] != "fail":
        o["13 companion"] = "fail" if heavy else "pass"
    return o


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 60)
    d = sources()
    f = pd.read_csv(paths.RESULTS + "parameters.csv")
    own = lambda r: f.loc[(f.period_d - r.P).abs().where(f.tic == r.tic).idxmin()]
    q = [neighbour(r, own(r))[0] for r in d[d.role == "neighbour"].itertuples()]
    q = pd.DataFrame(q)
    q.to_csv(paths.RESULTS + "neighbours.csv", index=False, float_format="%.5g")
    print(q.round(4).T.to_string())
    S = pd.read_parquet(paths.SIGNALS).set_index(["tic", "P"])
    kinds = sys.argv[1].split(",") if len(sys.argv) > 1 else [paths.NEW, "planet", "impostor"]
    d = d[d.role == "target"]
    found = listed(d)
    r = [target(x, S.loc[(x.tic, x.P)], found) for k in kinds for x in d[d.kind == k].itertuples()]
    r = pd.DataFrame(r)
    r.to_csv(paths.RESULTS + "speeds.csv", index=False, float_format="%.5g")
    print(r.round(3).to_string())
    print(found.to_string())
