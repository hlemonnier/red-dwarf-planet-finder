"""Look at one signal with none of this project's methods: NASA's light curves, a running median and a fold.

python src/simple_look.py 155565608 3.903733 3647.5400 look.png    (star, period in days, date of one transit)
"""

import concurrent.futures as cf
import io
import re
import sys
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

BUCKET = "https://stpubdata.s3.us-east-1.amazonaws.com/"
WINDOW = 361  # points of 2 minutes, 12 hours
BIN = 0.75  # hours


def get(url):
    return urllib.request.urlopen(url, timeout=60).read()


def sector(tic, s):
    i = f"{tic:016d}"
    folder = f"tess/public/tid/s{s:04d}/{i[:4]}/{i[4:8]}/{i[8:12]}/{i[12:]}/"
    keys = re.findall(r"<Key>([^<]+-s_lc\.fits)", get(f"{BUCKET}?list-type=2&prefix={folder}").decode())
    if not keys:
        return np.empty((2, 0))
    d = fits.open(io.BytesIO(get(BUCKET + keys[0])))[1].data
    ok = (d["QUALITY"] == 0) & np.isfinite(d["PDCSAP_FLUX"])
    t, f = d["TIME"][ok].astype(float), d["PDCSAP_FLUX"][ok].astype(float)
    return np.array([t, f / median_filter(f, WINDOW) - 1])


def fold(t, f, period, date):
    """mean brightness in ppm around the predicted transit, without the points beyond 5 sigma"""
    h = ((t - date + period / 2) % period - period / 2) * 24
    f = np.where(np.abs(f) < 5 * 1.4826 * np.median(np.abs(f)), f, np.nan)
    x = np.arange(-8, 9) * BIN
    parts = [f[np.abs(h - a) < BIN / 2] * 1e6 for a in x]
    return (
        x,
        np.array([np.nanmean(p) for p in parts]),
        np.array([np.nanstd(p) / np.isfinite(p).sum() ** 0.5 for p in parts]),
    )


if __name__ == "__main__":
    tic, period, date = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    with cf.ThreadPoolExecutor(12) as ex:
        t, f = np.concatenate(list(ex.map(lambda s: sector(tic, s), range(1, 110))), 1)
    x, y, e = fold(t, f, period, date)
    away = x != 0
    print(
        f"{len(t)} points, dip {-y[~away][0]:.0f} ppm at the predicted time, scatter of the other bins {y[away].std():.0f} ppm"
    )
    plt.errorbar(x, y, e, fmt="o")
    plt.axhline(0, color="0.7")
    plt.xlabel("hours from the predicted transit")
    plt.ylabel("brightness (ppm)")
    plt.title(f"TIC {tic}, {period} days")
    plt.savefig(sys.argv[4] if len(sys.argv) > 4 else "look.png", dpi=150)
