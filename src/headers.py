"""Read the star parameters (temperature, radius, magnitude, position) from the header of one light curve per star."""

import asyncio, aiohttp, sys, re, ssl, os, glob, pandas as pd, time

i, n = int(sys.argv[1]), int(sys.argv[2])
d = (
    pd.concat([pd.read_parquet(f) for f in glob.glob("data/list/*.parquet")])
    .sort_values(["tic", "sector"])
    .drop_duplicates("tic", keep="last")
)
d = d[d.tic % n == i].reset_index(drop=True)
W = ["RA_OBJ", "DEC_OBJ", "PMRA", "PMDEC", "TESSMAG", "TEFF", "LOGG", "MH", "RADIUS"]
rx = re.compile(rb"(%s)\s*=\s*([-+0-9.Ee]+)" % "|".join(W).encode())
ctx = ssl.create_default_context(
    cafile=os.environ.get("SSL_CERT_FILE")
)  # behind a proxy, name its certificates there


async def main():
    q = asyncio.Queue()
    [q.put_nowait(x) for x in zip(d.tic, d.key)]
    out = []
    bad = 0
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=128, ssl=ctx), trust_env=True) as s:

        async def w():
            nonlocal bad
            while not q.empty():
                t, k = q.get_nowait()
                for a in range(6):
                    try:
                        async with s.get(
                            "https://stpubdata.s3.us-east-1.amazonaws.com/" + k,
                            headers={"Range": "bytes=0-5759"},
                            timeout=aiohttp.ClientTimeout(total=30),
                        ) as r:
                            b = await r.read()
                            assert r.status == 206
                            break
                    except Exception:
                        b = None
                        await asyncio.sleep(0.5 * 2**a)
                if b is None:
                    bad += 1
                    continue
                out.append({"tic": t, **{x.decode(): float(y) for x, y in rx.findall(b)}})

        await asyncio.gather(*[w() for _ in range(128)])
    pd.DataFrame(out).to_parquet(f"data/hdr_{i}.parquet")
    print(i, len(out), "bad", bad)


asyncio.run(main())
