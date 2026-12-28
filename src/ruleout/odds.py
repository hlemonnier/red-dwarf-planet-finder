"""Check 11: the odds of a planet against every kind of eclipsing pair, with TRICERATOPS (Giacalone et al. 2021).

usage: odds.py prepare KIND,KIND   then   odds.py run TIC DRAWS REPEATS   then, after hidden.py,   odds.py gaia TIC DRAWS REPEATS
       odds.py pair TIC DRAWS REPEATS

"prepare" folds the light curves and downloads two cutouts and the Gaia field of each star. "run" needs `pip install triceratops`.
The package looks names up on a server and asks ESA for the Gaia field. Here the star is found by position and the field comes from
MAST, so that both work behind a restricted network. The odds are computed twice: with every neighbour, then without the neighbours
that which_star.py excludes by 3 sigma and without the companions that Gaia would have seen.

"gaia" computes them once more with what hidden.py found: the chance of a companion star of each mass is multiplied by the share of
its orbits that Gaia DR4 leaves. Where the speeds exclude any star at the period of the signal, the target is not a pair itself.

"pair" is for TIC 178807399, whose second star Gaia DR4 resolves: that star takes the place of the companions that the package draws."""

import contextlib, glob, io, json, os, pickle, re, sys, time, types, warnings, zipfile
import paths
import numpy as np, pandas as pd, requests
from paths import ROOT

warnings.filterwarnings("ignore")
WORK = f"{ROOT}/{paths.WORK}"


def prepare(kinds):
    import ephemeris, fold, refit, search_star, sheet, stars, timing

    K = pd.read_parquet(paths.READ)
    for _, x in timing.s[timing.s.kind.isin(kinds)].iterrows():
        D = fold.DUR[int(x.d)] * fold.DT
        F, _, t0, _ = search_star.download(int(x.tic), x.P)
        M = stars.mass(x)
        read = ephemeris.two_minute(int(x.tic), x.P)
        when = ephemeris.measure(read + refit.new(x), x.P, x.ep, D, M, float(x.RADIUS), len(read))
        P, ep = when["P"], when["T0"]
        T, Y, W, _k = sheet.folded(F, t0, P, ep, D, search_star.CLOCK[int(x.tic)])
        g = np.abs(T) < 2.6 * D
        b = sheet.binned(T[g], Y[g], W[g], np.arange(-2.6 * D, 2.6 * D + 1e-9, max(D / 10, 5 / 1440)))
        np.savez(
            f"{paths.WORK}odds/{paths.name(x.tic, x.P)}.npz", t=b[0], f=1 + b[1], e=b[2], P=P, ep=ep, D=D
        )
        g = f"{paths.WORK}odds/{x.tic}_gaia.json"
        for i in range(0 if os.path.exists(g) else 5):
            r = requests.post(
                "https://mast.stsci.edu/api/v0/invoke",
                data={
                    "request": json.dumps(
                        dict(
                            service="Mast.Catalogs.GaiaDR3.Cone",
                            params=dict(ra=x.RA_OBJ, dec=x.DEC_OBJ, radius=float(np.sqrt(0.1 / np.pi))),
                            format="json",
                            pagesize=50000,
                        )
                    )
                },
                timeout=240,
            ).json()
            if r["status"] == "COMPLETE":
                json.dump(
                    [
                        {
                            k: q[k]
                            for k in (
                                "phot_g_mean_mag",
                                "phot_bp_mean_mag",
                                "phot_rp_mean_mag",
                                "parallax",
                                "parallax_over_error",
                            )
                        }
                        for q in r["data"]
                    ],
                    open(g, "w"),
                )
                break
            time.sleep(6)
        S = sorted(K[K.tic == x.tic].sector)
        S = [S[0], S[-1]] if len(S) > 1 else S
        for n in S:
            p = f"{paths.WORK}odds/{x.tic}_{n}.fits"
            for i in range(0 if os.path.exists(p) else 5):
                r = requests.get(
                    "https://mast.stsci.edu/tesscut/api/v0.1/astrocut",
                    params=dict(ra=x.RA_OBJ, dec=x.DEC_OBJ, y=22, x=22, sector=n),
                    timeout=400,
                )
                if r.status_code == 200:
                    z = zipfile.ZipFile(io.BytesIO(r.content))
                    open(p, "wb").write(z.read([q for q in z.namelist() if q.endswith(".fits")][0]))
                    break
                time.sleep(8)


# companions that Gaia would have listed or flagged: separation (arcsec), magnitudes fainter than the star
GAIA_SEES = [(0.0, 0.0), (0.5, 0.0), (0.7, 1.0), (1.0, 2.5), (1.5, 4.5), (2.0, 6.0), (3.0, 7.5)]


def package(tic, ra, dec):
    """TRICERATOPS with its three downloads replaced by what prepare() saved"""
    import astroquery.gaia, lightkurve
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.table import Table
    from astroquery.mast import Catalogs

    class Field:
        ROW_LIMIT = -1

        def launch_job(self, adql, verbose=False):
            d = pd.DataFrame(json.load(open(f"{WORK}odds/{tic}_gaia.json"))).astype(float)
            d = d[d.phot_g_mean_mag < float(re.search(r"phot_g_mean_mag < (\S+)", adql).group(1))]
            return types.SimpleNamespace(get_results=lambda: Table.from_pandas(d))

        launch_job_async = launch_job

    def cutout(target=None, sector=None):
        h = types.SimpleNamespace(hdu=fits.open(f"{WORK}odds/{tic}_{sector}.fits"))
        return types.SimpleNamespace(download_all=lambda cutout_size=None: [h])

    astroquery.gaia.Gaia = Field()
    lightkurve.search_tesscut = cutout
    import triceratops.triceratops as tr

    class ByPosition:
        def query_object(self, name, radius=None, catalog=None):
            r = Catalogs.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius, catalog=catalog)
            i = [j for j in range(len(r)) if int(r["ID"][j]) == tic][0]
            return r[[i] + [j for j in range(len(r)) if j != i]]  # the target comes first

    tr.Catalogs = ByPosition()
    return tr


def aperture(tic, sector):
    from astropy.io import fits

    h = fits.open(f"{WORK}tpf/{tic}_{sector}.fits")
    k = [i for i in range(1, 30) if h[1].header.get(f"TTYPE{i}") == "FLUX"][0]
    m = np.argwhere(h[2].data & 2 > 0)
    return np.stack([m[:, 1] + h[1].header[f"1CRV{k}P"], m[:, 0] + h[1].header[f"2CRV{k}P"]], 1)


def use_hidden(tic):
    """puts the results of hidden.py in place of the package's prior on companions, by their difference in brightness in T"""
    import triceratops.marginal_likelihoods as ml

    d = pd.read_parquet(f"{WORK}out/hidden_{tic}.parquet")
    d = d.assign(p=d.planet * d.left, b=d.binary * d.left).groupby("mass")
    d = pd.DataFrame(dict(dt=d.dT.first().abs(), p=d.p.sum(), b=d.b.sum())).sort_values("dt")
    dt, p, b = d.to_numpy().T
    seps, contrasts = np.array(GAIA_SEES).T
    ml.limiting_separation = lambda magnitudes, files: np.abs(magnitudes[0])
    ml.lnprior_bound_TP = lambda M, plx, x: np.log(np.interp(x, dt, p) + 1e-300)
    ml.lnprior_bound_EB = lambda M, plx, x: np.log(np.interp(x, dt, b) + 1e-300)
    background = ml.lnprior_background
    ml.lnprior_background = lambda n, x: background(n, np.interp(x, contrasts, seps))


PAIRS = {
    178807399: 0.42
}  # mass of the second star, from its absolute magnitude in G (9.6), like GJ 411 and GJ 436


def use_known(mass, primary):
    """the target has one companion, of this mass, and no star stands behind it"""
    import triceratops.marginal_likelihoods as ml
    from triceratops.funcs import flux_relation

    dt = -2.5 * np.log10(flux_relation(np.array([mass])) / flux_relation(np.array([primary])))[0]
    ml.limiting_separation = lambda magnitudes, files: np.abs(magnitudes[0])
    ml.lnprior_bound_TP = ml.lnprior_bound_EB = lambda M, plx, x: -0.5 * ((x - dt) / 0.15) ** 2
    ml.lnprior_background = lambda n, x: np.full(np.shape(x), -np.inf)
    return dt


PLANETS = ["TP", "PTP", "STP", "DTP", "BTP", "NTP"]


def right_secondary():
    """TRICERATOPS 1.1.0 computes the second eclipse of a pair with the orbit in radii of the brighter star, where that of the
    star behind it is meant (its issue 58). The eclipse comes out too deep, and pairs that no second dip excludes are thrown out."""
    import triceratops.likelihoods as li

    as_released = li.simulate_EB_transit_p

    def simulate(time, R_EB, EB_fluxratio, P_orb, inc, a, R_s, u1, u2, ecc, argp, *more, **kw):
        flux, _ = as_released(
            time, R_EB, EB_fluxratio, P_orb, inc.copy(), a, R_s, u1, u2, ecc, argp, *more, **kw
        )
        companion = more[0]
        k = R_s / R_EB
        k[(k - 1.0) < 1e-6] *= 0.999
        behind = a / (R_EB * li.Rsun)
        w = (90 - argp + 180) * np.pi / 180
        pv = np.array([k, 0 * k, 0 * k + P_orb, behind, inc * np.pi / 180, ecc, w]).T
        li.tm_sec.set_data(np.linspace(-0.05, 0.05, 25))
        dark = 1 - np.min(li.tm_sec.evaluate_pv(pvp=pv, ldc=np.array([u1, u2]).T), axis=1)
        pair, other = EB_fluxratio / (1 - EB_fluxratio), companion / (1 - companion)
        return flux, (dark * pair / (1 + pair + other))[:, None]

    li.simulate_EB_transit_p = simulate


def probabilities(t, P, right=True):
    """of each scenario, from the likelihoods of TRICERATOPS. With right=True two more errors of version 1.1.0 are put right.

    Issue 51: each likelihood holds one 1 / sigma, and sigma is divided by the share of the light that the star gives. A neighbour
    is therefore rated too low, by the ratio of its share to that of the target.
    Issue 53: the prior of the period is not applied any more. It is put back as it was until 2022."""
    from triceratops.priors import lnprior_Porb_binary, lnprior_Porb_planet

    z = np.array(t.lnZ, float)
    if right:
        share = dict(zip(t.stars.ID.astype(int), t.stars.fluxratio))
        z += np.log(float(t.stars.fluxratio.iloc[0]) / t.probs.ID.astype(int).map(share).to_numpy(float))
        planet = t.probs.scenario.isin(PLANETS).to_numpy()
        z += np.where(planet, lnprior_Porb_planet(P, False), lnprior_Porb_binary(P))
    q = np.exp(z - z[np.isfinite(z)].max())
    return q / q.sum()


def run(s, draws, repeats, mode="run"):
    import starpix

    tic, name = int(s.tic), paths.name(s.tic, s.P)

    parallax = float(starpix.gaia(tic, 2016.0).parallax[0])
    # the TESS catalogue gives the places of the year 2000, and a near red dwarf has moved by several arcseconds since
    then = starpix.gaia(tic, 2000.0)
    then = pd.Series(then.sep.to_numpy(), then.source_id.astype(str))
    os.chdir(WORK + "odds")  # the package writes files where it runs
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())
    tr = package(tic, float(s.RA_OBJ), float(s.DEC_OBJ))
    if not os.environ.get("SECONDARY_AS_RELEASED"):
        right_secondary()
    z = np.load(f"{name}.npz")
    sectors = [int(f.split("_")[-1][:-5]) for f in sorted(glob.glob(f"{tic}_*.fits"))]
    depth = float(-np.average(z["f"][np.abs(z["t"]) < 0.35 * z["D"]] - 1))
    with quiet():
        t = tr.target(ID=tic, sectors=np.array(sectors))
    keep = ~t.stars.disposition.astype(str).isin(["ARTIFACT", "DUPLICATE", "SPLIT"])
    keep.iloc[0] = True
    t.stars = t.stars[keep].reset_index(drop=True)
    t.pix_coords = [c[keep.values] for c in t.pix_coords]
    with quiet():
        t.calc_depths(depth, [aperture(tic, n) for n in sectors])
    if np.isnan(t.stars.plx[0]):  # a few stars have no distance in the TESS catalogue: Gaia's
        t.stars.loc[0, "plx"] = parallax
    full = t.stars.copy()
    np.savetxt("gaia_sees.csv", np.array(GAIA_SEES), delimiter=",")
    test = pickle.load(open(f"{WORK}out/star_{s.kind}.pkl", "rb"))[name]
    left = test[test.z_star < 3]  # Gaia neighbours that the pixels do not exclude
    left = left.assign(sep=then.loc[left.gaia.astype(str)].to_numpy())
    out, full_table = {}, {}
    tags = ("all neighbours", "after the pixel test and Gaia")
    gaia, alone, single = mode == "gaia", False, []
    if mode == "pair":
        tags, single = ("with the known companion",), ["TP", "EB", "EBx2P"]
        print("companion fainter by", use_known(PAIRS[tic], float(t.stars.mass[0])), "in T")
    if gaia:
        tags = ("with the hidden companions of Gaia DR4",)
        use_hidden(tic)
        v = pd.read_csv(f"{ROOT}/{paths.RESULTS}speeds.csv").set_index("signal").loc[name]
        alone = v.heaviest_jupiters < 75
    for tag in tags:
        t.stars = full.copy()
        kw = {}
        if tag != "all neighbours":
            for i, q in t.stars.iloc[1:].iterrows():
                if not any(
                    abs(q["sep (arcsec)"] - a) < 2.5 and abs(q.Tmag - m) < 1
                    for a, m in zip(left.sep, left["T"])
                ):
                    t.stars.loc[i, "tdepth"] = 0.0
            kw = dict(contrast_curve_file="gaia_sees.csv", filt="TESS")
        fpp, nfpp, prob, old, lnz = [], [], 0, [], []
        for r in range(repeats):
            np.random.seed(r)
            with quiet():
                t.calc_probs(
                    time=z["t"],
                    flux_0=z["f"],
                    flux_err_0=float(np.median(z["e"])),
                    P_orb=float(z["P"]),
                    N=draws,
                    verbose=0,
                    exptime=600 / 86400,
                    nsamples=10,
                    parallel=True,
                    **kw,
                )
            mine = (t.probs.ID.astype(int) == tic).to_numpy()
            planet = mine & t.probs.scenario.isin(["TP", "PTP", "DTP"]).to_numpy()
            never = mine & t.probs.scenario.isin(single or ["EB", "EBx2P"]).to_numpy()
            for right in (False, True):
                q = probabilities(t, float(z["P"]), right)
                if alone or single:
                    q[never] = 0
                    q /= q.sum()
                (fpp if right else old).append(1 - float(q[planet].sum()))
                if right:
                    nfpp.append(float(q[~mine].sum()))
                else:
                    old[-1] = (old[-1], float(q[~mine].sum()))
            if not (alone or single):
                assert abs(old[-1][0] - float(t.FPP)) < 1e-3, (old[-1], float(t.FPP))
            prob = prob + q / repeats
            lnz.append(t.lnZ)
        top = t.probs[["ID", "scenario"]].assign(prob=prob).sort_values("prob", ascending=False).head(5)
        out[tag] = dict(
            FPP=fpp,
            NFPP=nfpp,
            released=old,
            neighbours=int((t.stars.tdepth > 0).sum() - 1),
            top=[(int(a), b, round(float(c), 4)) for a, b, c in top.values],
        )
        print(
            name,
            tag,
            f"FPP {np.mean(fpp):.4f} +- {np.std(fpp):.4f}, NFPP {np.mean(nfpp):.4f}",
            "as released:",
            np.round(np.mean(old, 0), 4),
            out[tag]["top"],
        )
        full_table[tag] = dict(
            ID=t.probs.ID.astype(int).tolist(),
            scenario=t.probs.scenario.tolist(),
            lnz=np.array(lnz).tolist(),
            share={int(i): float(v) for i, v in zip(t.stars.ID, t.stars.fluxratio)},
            sep={int(i): float(v) for i, v in zip(t.stars.ID, t.stars["sep (arcsec)"])},
        )
    f = f"{WORK}out/odds{'' if mode == 'run' else '_' + mode}_{name}.json"
    json.dump(dict(depth=depth, odds=out), open(f, "w"))
    json.dump(dict(P=float(z["P"]), tables=full_table), open(f.replace("out/odds", "out/table"), "w"))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2].split(","))
    else:
        signals = pd.read_parquet(ROOT / paths.SIGNALS)
        for _, s in signals[signals.tic == int(sys.argv[2])].iterrows():
            os.chdir(ROOT)
            run(s, int(sys.argv[3]), int(sys.argv[4]), sys.argv[1])
