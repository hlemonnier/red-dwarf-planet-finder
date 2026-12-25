"""How faint a star the Gaia DR4 catalogue still shows next to a bright one, measured on the catalogue itself.

In dense fields of the Milky Way, background stars fall anywhere around a bright star. Fewer of them close to it than expected from
the ring at 5 to 7 arcsec means that Gaia misses the others. Writes results/ruleout/gaia_completeness.csv."""

import os
import archives, paths
import numpy as np, pandas as pd

FIELDS = ((270.0, -29.0), (262.0, -33.0), (277.0, -20.0))
RINGS = [0.7, 1.25, 2.0, 3.0, 4.0, 5.0]
FAINTER = [0, 5, 6, 6.5, 7, 7.5, 8, 9]
BATCH = 60


def pairs():
    p = archives.D + "bright.parquet"
    if not os.path.exists(p):
        d = [
            archives.query(
                "SELECT TOP 900 source_id, ra, dec, phot_g_mean_mag FROM gaiadr4.gaia_source WHERE "
                f"1=CONTAINS(POINT(ra, dec), CIRCLE({a}, {b}, 2.5)) AND phot_g_mean_mag BETWEEN 10.0 AND 11.2"
            )
            for a, b in FIELDS
        ]
        pd.concat(d, ignore_index=True).to_parquet(p)
    bright = pd.read_parquet(p)
    found = []
    for i in range(0, len(bright), BATCH):
        g, f = bright.iloc[i : i + BATCH], f"{archives.D}around_{i}.parquet"
        if not os.path.exists(f):
            near = " OR ".join(
                f"1=CONTAINS(POINT(ra, dec), CIRCLE({r.ra}, {r.dec}, 0.00195))" for r in g.itertuples()
            )
            archives.query(
                f"SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr4.gaia_source WHERE {near}"
            ).to_parquet(f)
        d = pd.read_parquet(f)
        for r in g.itertuples():
            s = np.hypot((d.ra - r.ra) * np.cos(np.radians(r.dec)), d.dec - r.dec) * 3600
            k = (s < 7) & (d.source_id != r.source_id)
            found.append(pd.DataFrame(dict(sep=s[k], fainter=d.phot_g_mean_mag[k] - r.phot_g_mean_mag)))
    return pd.concat(found), len(bright)


if __name__ == "__main__":
    d, n = pairs()
    rows = []
    for a, b in zip(FAINTER, FAINTER[1:]):
        k = d[d.fainter.between(a, b, inclusive="left")]
        expected = k.sep.between(5, 7).sum() / (7**2 - 5**2)
        for r0, r1 in zip(RINGS, RINGS[1:]):
            seen = k.sep.between(r0, r1, inclusive="left").sum()
            e = expected * (r1**2 - r0**2)
            # never above 95%, the most that these numbers of stars can show
            rows.append((a, b, r0, r1, seen, e, min(0.95, seen / e)))
    t = pd.DataFrame(
        rows, columns="fainter_from fainter_to arcsec_from arcsec_to seen expected share".split()
    )
    t.to_csv(paths.RESULTS + "gaia_completeness.csv", index=False, float_format="%.3g")
    print(n, "bright stars")
    print(t.pivot(index="fainter_from", columns="arcsec_from", values="share").round(2).to_string())
