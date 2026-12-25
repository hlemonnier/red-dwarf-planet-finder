"""Read the star parameters (temperature, radius, magnitude, position) from the header of one light curve per star."""

import sys, re, glob, time, requests, pandas as pd, concurrent.futures as cf

i, n = int(sys.argv[1]), int(sys.argv[2])
d = (
    pd.concat([pd.read_parquet(f) for f in glob.glob("data/list/*.parquet")])
    .sort_values(["tic", "sector"])
    .drop_duplicates("tic", keep="last")
)
d = d[d.tic % n == i].reset_index(drop=True)
W = ["RA_OBJ", "DEC_OBJ", "PMRA", "PMDEC", "TESSMAG", "TEFF", "LOGG", "MH", "RADIUS"]
rx = re.compile(rb"(%s)\s*=\s*([-+0-9.Ee]+)" % "|".join(W).encode())
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=128))


def one(tic, key):
    for a in range(6):
        try:
            r = S.get(
                "https://stpubdata.s3.us-east-1.amazonaws.com/" + key,
                headers={"Range": "bytes=0-5759"},
                timeout=30,
            )
            if r.status_code == 206:
                return {"tic": tic, **{x.decode(): float(y) for x, y in rx.findall(r.content)}}
        except requests.RequestException:
            pass
        time.sleep(0.5 * 2**a)


with cf.ThreadPoolExecutor(128) as ex:
    r = list(ex.map(one, d.tic, d.key))
out = [x for x in r if x]
pd.DataFrame(out).to_parquet(f"data/hdr_{i}.parquet")
print(i, len(out), "bad", len(r) - len(out))
