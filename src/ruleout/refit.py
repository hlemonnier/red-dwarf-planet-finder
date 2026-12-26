"""Period, date and size from the 2-minute data plus the unseen sectors measured by photometry.py"""

import concurrent.futures as cf
import os

import paths  # sets the import path
import numpy as np, pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.io import fits
from astropy.time import Time

import fit, fold, starpix, stars, timing, unseen

SIGNALS = timing.s[timing.s.kind.isin(paths.CHECKED)]


def late(f):
    """days to add to the times of a full-frame cutout: they are corrected for the travel of light towards the middle of the
    detector, up to 0.8 minutes wrong for the star"""
    h = fits.open(f)
    d, star = h[1].data, SkyCoord(h[0].header["RA_OBJ"], h[0].header["DEC_OBJ"], unit="deg")
    k = np.where(np.isfinite(d["TIME"]) & (d["TIME"] > 0))[0][::50]
    t, used = d["TIME"][k].astype(float), d["TIMECORR"][k].astype(float)
    time = Time(t - used + 2457000, format="jd", scale="tdb")
    earth = get_body_barycentric("earth", time).xyz.to(u.au).value
    return t, star.cartesian.xyz.value @ earth * 499.004784 / 86400 - used


def new(x):
    """the light curves that photometry.py made of the unseen sectors: time, brightness, exposure"""
    o = []
    for r in unseen.load(x, True):
        t, f = r["time"].astype(float), f"{paths.WORK}cut/{x.tic}_{r['sector']}.fits"
        if os.path.exists(f):
            t = t + np.interp(t, *late(f))
        o.append((t, r["flux"].astype(float), max(fold.DT, float(r["dt"]))))
    return o


def one(x):
    return fit.one((int(x.tic), float(x.P), float(x.ep), int(x.d), new(x)))


def parameters(r):
    """what a table or an upload needs, in the usual units"""
    s = pd.read_parquet(stars.TARGETS).set_index("tic")
    un = pd.concat([pd.read_parquet(f"{timing.H}out/unseen_{k}.parquet") for k in paths.CHECKED])
    un = un.set_index(["tic", "P"])
    o = []
    for x in r.itertuples():
        t, u = x.tic, un.loc[(x.tic, x.P0)]
        R = float(s.RADIUS[t])
        ar = x.a_au / (0.00465047 * R)
        M = stars.mass(s.loc[t])
        h = np.linspace(-0.12, 0.12, 2001)
        dip = -fit.model(h, x.P, x.rprs, x.b, M, R)
        half = lambda b: np.sqrt(max((1 + x.rprs) ** 2 - b**2, 0)) / ar / np.pi * x.P * 12
        inc = lambda b: np.degrees(np.arccos(b / ar))
        # signal to noise of all the data: the search and the unseen sectors
        snr = np.hypot(u.in_dep / u.in_err, 0 if np.isnan(u.un_dep) else u.un_dep / u.un_err)
        o.append(
            dict(
                tic=t,
                period_d=x.P,
                period_err_d=x.P_err,
                transit_BJD=x.T0 + 2457000,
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
                distance_pc=1000 / float(starpix.gaia(t, 2016.0).parallax[0]),
                combined_snr=snr,
            )
        )
    return pd.DataFrame(o)


if __name__ == "__main__":
    with cf.ProcessPoolExecutor(3) as ex:
        r = pd.DataFrame(list(ex.map(one, [a for _, a in SIGNALS.iterrows()])))
    r.to_parquet(timing.H + "out/refit.parquet")
    parameters(r).to_csv(paths.RESULTS + "parameters.csv", index=False, float_format="%.12g")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(r.round(6).T.to_string())
