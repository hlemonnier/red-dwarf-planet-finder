"""List every 2-minute light curve in NASA's public TESS bucket (one small parquet per sector)."""

import re, sys, os, requests, pandas as pd, concurrent.futures as cf

B = "https://stpubdata.s3.us-east-1.amazonaws.com/"
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64, max_retries=5))
rk = re.compile(r"<Key>([^<]+_lc\.fits)</Key>")


def page(prefix, after):
    p = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    if after:
        p["start-after"] = after
    t = S.get(B, params=p, timeout=60).text
    keys = re.findall(r"<Key>([^<]+)</Key>", t)
    return [k for k in keys if k.endswith("-s_lc.fits")], (
        keys[-1] if keys and "<IsTruncated>true" in t else None
    )


def shard(a):
    s, top = a
    pre = f"tess/public/tid/s{s:04d}/{top}"
    out = []
    after = None
    while True:
        k, after = page(pre, after)
        out += k
        if after is None:
            return out


def tops(s):
    t = S.get(
        B,
        params={
            "list-type": "2",
            "prefix": f"tess/public/tid/s{s:04d}/",
            "delimiter": "/",
            "max-keys": "1000",
        },
        timeout=60,
    ).text
    a = re.findall(r"<Prefix>tess/public/tid/s\d+/(\d+/)</Prefix></Common", t)
    r = []
    for x in a:
        t = S.get(
            B,
            params={
                "list-type": "2",
                "prefix": f"tess/public/tid/s{s:04d}/{x}",
                "delimiter": "/",
                "max-keys": "1000",
            },
            timeout=60,
        ).text
        r += re.findall(r"<Prefix>tess/public/tid/s\d+/(\d+/\d+/)</Prefix></Common", t)
    return [(s, x) for x in r]


os.makedirs("data/list", exist_ok=True)
todo = [s for s in range(1, 110) if not os.path.exists(f"data/list/{s}.parquet")]
with cf.ThreadPoolExecutor(64) as ex:
    sh = dict(zip(todo, ex.map(tops, todo)))
    futs = {s: [ex.submit(shard, a) for a in v] for s, v in sh.items()}
    for s, f in futs.items():
        k = sorted(sum((x.result() for x in f), []))
        d = pd.DataFrame({"key": k})
        d["tic"] = d.key.str.extract(r"-s\d{4}-(\d{16})-")[0].astype("int64")
        d["sector"] = s
        d.to_parquet(f"data/list/{s}.parquet")
