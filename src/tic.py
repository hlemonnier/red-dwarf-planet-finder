"""Neighbours of a star in the TIC catalogue (which contains Gaia), read from NASA's bucket by position."""

import io, numpy as np, pandas as pd, requests, pyarrow.parquet as pq
from astropy_healpix import HEALPix
from astropy.coordinates import SkyCoord
import astropy.units as u

B = "https://stpubdata.s3.us-east-1.amazonaws.com/tess/public/hats/tic/tic/"
S = requests.Session()
_p = None


class Http(io.RawIOBase):
    def __init__(s, url):
        s.u = url
        s.p = 0
        s.n = int(S.head(url, timeout=30).headers["Content-Length"])

    def readable(s):
        return True

    def seekable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = {0: o, 1: s.p + o, 2: s.n + o}[w]
        return s.p

    def read(s, n=-1):
        if n < 0:
            n = s.n - s.p
        if n == 0 or s.p >= s.n:
            return b""
        b = S.get(s.u, headers={"Range": f"bytes={s.p}-{min(s.p + n, s.n) - 1}"}, timeout=60).content
        s.p += len(b)
        return b

    def readinto(s, b):
        d = s.read(len(b))
        b[: len(d)] = d
        return len(d)


def parts():
    global _p
    if _p is None:
        _p = set(
            map(
                tuple,
                pd.read_csv(io.StringIO(S.get(B + "partition_info.csv", timeout=30).text)).values.tolist(),
            )
        )
    return _p


def cone(ra, dec, r=90.0, cols=None):
    """all catalogue stars within r arcsec"""
    c = SkyCoord(ra * u.deg, dec * u.deg)
    h29 = HEALPix(nside=2**29, order="nested", frame="icrs")
    hk = HEALPix(nside=2**10, order="nested", frame="icrs")
    cells = hk.cone_search_skycoord(c, radius=(r + 5) * u.arcsec)
    out = []
    files = {}
    for z in cells:
        for o in range(0, 11):
            if (o, int(z) >> (2 * (10 - o))) in parts():
                files.setdefault((o, int(z) >> (2 * (10 - o))), []).append((int(z) << 38, (int(z) + 1) << 38))
                break
    for (o, p), rg in files.items():
        f = pq.ParquetFile(Http(B + f"dataset/Norder={o}/Dir={p // 10000 * 10000}/Npix={p}.parquet"))
        ix = f.schema_arrow.names.index("_healpix_29")
        for g in range(f.metadata.num_row_groups):
            st = f.metadata.row_group(g).column(ix).statistics
            if st is None or any(st.min <= b and st.max >= a for a, b in rg):
                out.append(f.read_row_group(g, columns=cols).to_pandas())
    d = pd.concat(out)
    q = SkyCoord(d.ra.values * u.deg, d.dec.values * u.deg)
    d["sep"] = q.separation(c).arcsec
    return d[d.sep < r].sort_values("sep")


def around(ra, dec, tic, tmag, when, r=80.0, dm=7.0, n=30):
    """target first, then its neighbours up to dm magnitudes fainter, at the date of the observation (proper motion from J2000)"""
    d = cone(
        ra,
        dec,
        r,
        [
            "_healpix_29",
            "ID",
            "ra",
            "dec",
            "pmRA",
            "pmDEC",
            "Tmag",
            "plx",
            "rad",
            "Teff",
            "GAIA",
            "disposition",
            "duplicate_id",
        ],
    )
    d = (
        pd.concat([d[d.ID == tic], d[(d.ID != tic) & (d.Tmag < tmag + dm) & d.disposition.isna()]])
        .head(n)
        .copy()
    )
    y = when - 2000.0
    d["ra"] = d.ra.astype(float) + d.pmRA.astype(float).fillna(0) / 3.6e6 * y / np.cos(np.radians(dec))
    d["dec"] = d.dec.astype(float) + d.pmDEC.astype(float).fillna(0) / 3.6e6 * y
    return d.reset_index(drop=True)
