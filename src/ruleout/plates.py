"""Check 9, the pictures: each star on old photographic plates. Orange: where the star is today. Blue: where it was then."""

import paths
import pandas as pd, numpy as np, requests, json, starpix, time, warnings

warnings.filterwarnings("ignore")
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

s = pd.read_parquet(paths.SIGNALS)
s = s[s.kind == paths.NEW].drop_duplicates("tic")
V = ["poss1_red", "poss1_blue", "poss2ukstu_blue", "poss2ukstu_red", "poss2ukstu_ir"]
fig, ax = plt.subplots(len(s), 5, figsize=(16, 3.2 * len(s)))
out = []
for i, x in enumerate(s.itertuples()):
    g = starpix.gaia(x.tic, 2026.0)
    ra, de = g.ra1[0], g.de1[0]
    j = [
        q
        for q in json.load(open(f"{paths.WORK}gaia/{x.tic}.json"))
        if str(q["source_id"]) == str(g.source_id[0])
    ][0]
    for k, v in enumerate(V):
        f = f"{paths.WORK}dss/{x.tic}_{v}.fits"
        try:
            h = fits.open(f)
        except Exception:
            for tr in range(6):
                try:
                    r = requests.get(
                        "https://archive.stsci.edu/cgi-bin/dss_search",
                        params=dict(
                            v=v, r=f"{ra:.6f}", d=f"{de:.6f}", e="J2000", h=3, w=3, f="fits", c="none"
                        ),
                        timeout=90,
                    )
                    open(f, "wb").write(r.content)
                    time.sleep(0.5)
                    break
                except Exception:
                    time.sleep(5 * (tr + 1))
            try:
                h = fits.open(f)
            except Exception:
                ax[i, k].set_title(f"{v}: none", fontsize=8)
                ax[i, k].axis("off")
                continue
        hd = h[0].header
        im = h[0].data.astype(float)
        d = hd.get("DATE-OBS", "")[:10]
        y = float(d[:4]) + float(d[5:7]) / 12 if "-" in d else (1900 + int(d[-2:]) if "/" in d else np.nan)
        w = WCS(hd)
        c = np.cos(np.radians(de))
        r0, d0 = j["ra"] + j["pmra"] / 3.6e6 / c * (y - 2016), j["dec"] + j["pmdec"] / 3.6e6 * (y - 2016)
        X, Y = w.all_world2pix([ra, r0], [de, d0], 0)
        sc = np.abs(hd.get("CDELT1", 0) or np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600
        sc = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600
        mv = np.hypot((ra - r0) * c, de - d0) * 3600
        H = 30 / sc
        a = ax[i, k]
        q = np.percentile(im, [5, 99.7])
        a.imshow(im, cmap="gray_r", vmin=q[0], vmax=q[1], origin="lower")
        a.set_xlim(X[0] - H, X[0] + H)
        a.set_ylim(Y[0] - H, Y[0] + H)
        a.plot(X[0], Y[0], "o", mfc="none", mec="#f47230", ms=16, mew=1.6)
        a.plot(X[1], Y[1], "+", color="#257de0", ms=12, mew=1.6)
        a.set_title(f'TIC {x.tic}\n{v} {d} moved {mv:.1f}"', fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
        out.append((x.tic, v, d, round(mv, 1)))
plt.tight_layout()
plt.savefig(paths.RESULTS + "plates.png", dpi=60)
print(
    pd.DataFrame(out, columns="tic plate date moved".split())
    .pivot(index="tic", columns="plate", values=["date", "moved"])
    .to_string()
)
