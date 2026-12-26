"""The share of the light of TIC 806647328 in NASA's aperture, measured on the pixels, sector by sector, next to the one NASA used.

Its two twins are 1.8 arcseconds apart, and the catalogue of the pipeline counts their light twice. Writes data/large/crowded.json, with
the four signals of the star, whose transits are masked when another one is checked."""

import paths
import concurrent.futures as cf, glob, json

import pandas as pd
from astropy.io import fits

import crowded, fold, starpix

TIC = 806647328


def share(f):
    b = open(f, "rb").read()
    r = starpix.sector(TIC, b, False, 12 * fold.DT)
    h = fits.getheader(f, 1)
    flux = fits.getdata(f, 1)["FLUX"]
    return dict(sector=r["sector"], nasa=h["CROWDSAP"], pixels=float(r["share"]), pixels_used=flux.shape[1:])


if __name__ == "__main__":
    with cf.ProcessPoolExecutor(3) as ex:
        r = pd.DataFrame(ex.map(share, sorted(glob.glob(f"{paths.WORK}tpf/{TIC}_*.fits"))))
    r = r.sort_values("sector")
    print(r.to_string())
    s = pd.read_parquet(paths.SIGNALS).query("tic == @TIC")
    hours = 0.75 * fold.DUR[s.d] * fold.DT * 24 + 1 / 6
    signals = [[float(p), float(e), round(float(h), 2)] for p, e, h in zip(s.P, s.ep, hours)]
    shares = {
        str(int(q.sector)): dict(nasa=round(q.nasa, 4), pixels=round(q.pixels, 4)) for q in r.itertuples()
    }
    json.dump({str(TIC): dict(signals=signals, shares=shares)}, open(crowded.FILE, "w"), indent=1)
