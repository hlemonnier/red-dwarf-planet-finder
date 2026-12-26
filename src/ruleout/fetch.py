"""2-minute pixels, full-frame cutouts of the sectors never read, Gaia DR3 neighbours, old plates"""

import paths
import pandas as pd, numpy as np, requests, concurrent.futures as cf, os, json, io, zipfile, time

s = pd.read_parquet(paths.SIGNALS)
K = pd.read_parquet(paths.READ)
K = K[K.tic.isin(s.tic)]
B = "https://stpubdata.s3.us-east-1.amazonaws.com/"


def get(u, **k):
    for i in range(5):
        try:
            r = requests.get(u, timeout=240, **k)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(4 * (i + 1))
    return None


def tpf(a):
    t, sec, key = a
    p = f"{paths.WORK}tpf/{t}_{sec}.fits"
    if not os.path.exists(p):
        b = get(B + key.replace("_lc.fits", "_tp.fits"))
        if b:
            open(p + ".t", "wb").write(b)
            os.rename(p + ".t", p)
    return os.path.exists(p)


def pos(x):  # position in 2022, proper motion applied
    return x.RA_OBJ + x.PMRA / 3.6e6 * 6.5 / np.cos(np.radians(x.DEC_OBJ)) if np.isfinite(
        x.PMRA
    ) else x.RA_OBJ, x.DEC_OBJ + (x.PMDEC / 3.6e6 * 6.5 if np.isfinite(x.PMDEC) else 0)


def star(x):
    t = x.tic
    g = f"{paths.WORK}gaia/{t}.json"
    if not os.path.exists(g):
        for i in range(4):
            try:
                r = requests.post(
                    "https://mast.stsci.edu/api/v0/invoke",
                    data={
                        "request": json.dumps(
                            dict(
                                service="Mast.Catalogs.GaiaDR3.Cone",
                                params=dict(ra=x.RA_OBJ, dec=x.DEC_OBJ, radius=0.06),
                                format="json",
                                pagesize=20000,
                            )
                        )
                    },
                    timeout=180,
                ).json()
                if r["status"] == "COMPLETE":
                    json.dump(r["data"], open(g, "w"))
                    break
            except Exception:
                pass
            time.sleep(5)
    ra, de = pos(x)
    j = json.loads(
        get("https://mast.stsci.edu/tesscut/api/v0.1/sector", params=dict(ra=ra, dec=de)) or b'{"results":[]}'
    )
    have = set(K[K.tic == t].sector)
    for q in j["results"]:
        n = int(q["sector"])
        if n in have:
            continue
        p = f"{paths.WORK}cut/{t}_{n}.fits"
        if os.path.exists(p):
            continue
        b = get(
            "https://mast.stsci.edu/tesscut/api/v0.1/astrocut",
            params=dict(ra=ra, dec=de, y=15, x=15, sector=n),
        )
        if b:
            z = zipfile.ZipFile(io.BytesIO(b))
            m = [i for i in z.namelist() if i.endswith(".fits")]
            if m:
                open(p, "wb").write(z.read(m[0]))
    return t, sorted(int(q["sector"]) for q in j["results"] if int(q["sector"]) not in have)


if __name__ == "__main__":
    u = s.drop_duplicates("tic").sort_values("kind", key=lambda k: k != paths.NEW)
    with cf.ThreadPoolExecutor(5) as ex:
        R = list(ex.map(star, list(u.itertuples())))
    json.dump({str(a): b for a, b in R}, open(paths.WORK + "unseen.json", "w"))
    print(
        "cut",
        sum(len(b) for _, b in R),
        len(os.listdir(paths.WORK + "cut")),
        "gaia",
        len(os.listdir(paths.WORK + "gaia")),
        flush=True,
    )
    J = [(k.tic, k.sector, k.key) for k in K.itertuples()]
    print(len(J), "tpf")
    with cf.ThreadPoolExecutor(6) as ex:
        print(sum(ex.map(tpf, J)))
