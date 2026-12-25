"""List every transit report of NASA's own pipeline (single and multi-sector runs) for the red dwarfs of the sample."""

import re, requests, pandas as pd, concurrent.futures as cf

B = "https://stpubdata.s3.us-east-1.amazonaws.com/"
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64, max_retries=5))


def get(**p):
    return S.get(B, params={"list-type": "2", "max-keys": "1000", **p}, timeout=60).text


def subs(p):
    out = []
    tok = None
    while True:
        t = get(prefix=p, delimiter="/", **({"continuation-token": tok} if tok else {}))
        out += [x for x in re.findall(r"<Prefix>([^<]+)</Prefix></Common", t)]
        m = re.search(r"<NextContinuationToken>([^<]+)", t)
        if not m:
            return out
        tok = m.group(1)


top = [x for x in subs("tess/public/tid/") if re.search(r"s\d{4}(-s\d{4})?/$", x)]
print(len(top), [x.split("/")[-2] for x in top if "-s" in x])


def keys(p):
    out = []
    a = None
    while True:
        t = get(prefix=p, **({"start-after": a} if a else {}))
        k = re.findall(r"<Key>([^<]+)</Key>", t)
        out += [x for x in k if x.endswith(("_dvr.xml", "_dvt.fits", "_dvm.pdf", "_dvs.pdf"))]
        if "<IsTruncated>true" not in t:
            return out
        a = k[-1]


with cf.ThreadPoolExecutor(64) as ex:
    l1 = [(p, q) for p, qs in zip(top, ex.map(subs, top)) for q in qs]
    l2 = [r for rs in ex.map(lambda a: subs(a[1]), l1) for r in rs]
    print(len(l2), "shards")
    K = [k for ks in ex.map(keys, l2) for k in ks]
d = pd.DataFrame({"key": K})
d["tic"] = d.key.str.extract(r"-(\d{16})-")[0].astype("int64")
d["run"] = d.key.str.extract(r"tid/([^/]+)/")[0]
d["kind"] = d.key.str.extract(r"_(dv.)\.")[0]
print(len(d), d.kind.value_counts().to_dict())
t = pd.read_parquet("data/targets.parquet").tic
d = d[d.tic.isin(t)]
d.to_parquet("data/dv.parquet")
x = d[d.kind == "dvr"]
print("red dwarfs with a NASA detection report", x.tic.nunique(), len(x))
