"""Check 9, the numbers: is there a star at the place where the target was during its transits? Gaia saw that place in 2016, the plates
before. Also what Gaia's speed measurements allow: for bright stars their error gives the scatter of the speed."""

import paths
import pandas as pd, numpy as np, json, transits, starpix, stars, warnings

warnings.filterwarnings("ignore")
from astropy.io import fits
from astropy.wcs import WCS

H = paths.WORK
s = pd.read_parquet(paths.SIGNALS)
s = s[s.kind.isin(paths.CHECKED)]
V = ["poss1_red", "poss1_blue", "poss2ukstu_blue", "poss2ukstu_red", "poss2ukstu_ir"]
out = []
gd = []
for x in s.itertuples():
    J = json.load(open(H + f"gaia/{x.tic}.json"))
    g = pd.DataFrame(J)
    e = transits.table(x)[0]
    tm = 2000 + (e["t"].mean() + 2457000 - 2451545) / 365.25
    src = str(starpix.gaia(x.tic, 2026.0).source_id[0])
    j = [q for q in J if str(q["source_id"]) == src][0]
    c = np.cos(np.radians(j["dec"]))
    pos = lambda y: (j["ra"] + j["pmra"] / 3.6e6 / c * (y - 2016), j["dec"] + j["pmdec"] / 3.6e6 * (y - 2016))
    r, d = pos(tm)
    sep = np.hypot((g.ra - r) * c, g.dec - d) * 3600
    k = g.source_id.astype(str) != str(j["source_id"])
    q = g[k].assign(sep=sep[k]).sort_values("sep").iloc[0]
    f = np.load(H + f"odds/{paths.name(x.tic, x.P)}.npz")
    dep = -np.average(f["f"][np.abs(f["t"]) < 0.35 * f["D"]] - 1)
    G = j["phot_g_mean_mag"]
    dm = -2.5 * np.log10(dep)
    mv = j["pm"] / 1000 * (tm - 2016)
    rve, n = j["radial_velocity_error"], j["rv_nb_transits"]
    # the published error is that of the median of n speeds, but only for bright stars (method 1). An eclipsing companion on a circular
    # orbit scatters them by its amplitude over root 2.
    bright = j["rv_method_used"] == 1
    scatter = np.sqrt(2 * n / np.pi) * np.sqrt(max(rve**2 - 0.11**2, 0)) if bright else np.nan
    m2 = np.arange(0.5, 700, 0.1) / 1047.6
    M = stars.mass(x) if stars.LARGE else x.RADIUS  # of a red dwarf, in Suns, is close to its radius
    K = 212.9 * m2 / (M + m2) ** (2 / 3) / x.P ** (1 / 3)
    heaviest = 1047.6 * m2[np.searchsorted(K, scatter * np.sqrt(2))] if bright else np.nan
    gd.append(
        dict(
            tic=x.tic,
            P=x.P,
            G=round(G, 2),
            dep=round(dep * 1e6),
            faintest_G_100pct=round(G + dm, 1),
            year=round(tm, 1),
            moved_since_gaia=round(mv, 1),
            nearest=round(q.sep, 1),
            nearest_G=round(q.phot_g_mean_mag, 1),
            ruwe=round(j["ruwe"], 2),
            nss=j["non_single_star"],
            speeds=n,
            speed_scatter_km_s=round(scatter, 2),
            speed_p=j["rv_chisq_pvalue"],
            heaviest_companion_jupiters=round(heaviest, 1),
        )
    )
    for v in V:
        try:
            h = fits.open(H + f"dss/{x.tic}_{v}.fits")
        except Exception:
            continue
        hd = h[0].header
        im = h[0].data.astype(float)
        D = hd.get("DATE-OBS", "")[:10]
        y = float(D[:4]) + float(D[5:7]) / 12 if "-" in D else 1900 + int(D[-2:])
        w = WCS(hd)
        px_ = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600
        yy, xxx = np.mgrid[: im.shape[0], : im.shape[1]]
        bg = np.median(im)

        def ap(ra, de):
            X, Y = w.all_world2pix(ra, de, 0)
            rr = np.hypot(xxx - X, yy - Y) * px_
            a = rr < 2.5
            b = (rr > 8) & (rr < 14)
            return (im[a].mean() - np.median(im[b])) if a.sum() > 3 and b.sum() > 20 else np.nan

        rng = np.random.default_rng(0)
        nn = im.shape[0]
        X = rng.uniform(15, nn - 15, 600)
        Y = rng.uniform(15, nn - 15, 600)
        q0 = np.array([ap(*w.all_pix2world(a, b, 0)) for a, b in zip(X, Y)])
        med = np.nanmedian(q0)
        sd = 1.4826 * np.nanmedian(np.abs(q0 - med))
        gg = g.copy()
        pm = np.nan_to_num(gg.pmra.astype(float).values), np.nan_to_num(gg.pmdec.astype(float).values)
        ra = gg.ra + pm[0] / 3.6e6 / c * (y - 2016)
        de = gg.dec + pm[1] / 3.6e6 * (y - 2016)
        z = np.array([(ap(a, b) - med) / sd for a, b in zip(ra, de)])
        mag = (
            gg.phot_rp_mean_mag.fillna(gg.phot_g_mean_mag).astype(float)
            if v != "poss1_blue" and v != "poss2ukstu_blue"
            else gg.phot_bp_mean_mag.fillna(gg.phot_g_mean_mag).astype(float)
        )
        mag = gg.phot_g_mean_mag.astype(float)
        ok = np.isfinite(z) & np.isfinite(mag)
        o = np.argsort(mag[ok].values)
        mm = mag[ok].values[o]
        zz = z[ok][o]
        lim = max(
            [
                a
                for a in np.arange(14, 21.5, 0.25)
                if ((mm > a - 0.75) & (mm < a + 0.25)).sum() >= 2
                and (zz[(mm > a - 0.75) & (mm < a + 0.25)] > 4).mean() >= 0.8
            ]
            or [np.nan]
        )
        rt, dt = pos(y)
        zt = (ap(r, d) - med) / sd
        out.append(
            (
                x.tic,
                v,
                round(y, 1),
                round(np.hypot((r - rt) * c, d - dt) * 3600, 1),
                round(zt, 1),
                round(lim, 2),
            )
        )
pd.set_option("display.width", 250, "display.max_columns", 40)
print(pd.DataFrame(gd).to_string())
o = pd.DataFrame(out, columns="tic plate year moved z limit".split())
print(o.to_string())
pd.DataFrame(gd).to_parquet(H + "out/bg.parquet")
o.to_parquet(H + "out/plates.parquet")
