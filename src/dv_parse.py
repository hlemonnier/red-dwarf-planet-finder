"""Read NASA's own transit reports: every signal its pipeline found on the red dwarfs of the sample, with its tests and the TOI number if any."""

import re, sys, requests, pandas as pd, concurrent.futures as cf, itertools

B = "https://stpubdata.s3.us-east-1.amazonaws.com/"


def val(t, name, a="value"):
    m = re.search(r'<dv:%s\b[^>]*?\b%s="([^"]*)"' % (name, a), t)
    return float(m.group(1)) if m else None


def par(t, n):
    m = re.search(r'name="%s"[^>]*?value="([^"]*)"' % n, t)
    return float(m.group(1)) if m else None


def parse(k, t):
    h = t[: t.find("<dv:planetResults")]
    o = []
    toi = re.search(r'\btoiId="(\d+)"', h)
    mt = re.findall(r"<dv:matchedToiId>([^<]+)", h)
    for p in t.split("<dv:planetResults ")[1:]:
        a = re.search(r'\btoiId="([^"]+)"', p[:300])
        f = p[: p.find("</dv:allTransitsFit>")]
        c = re.search(r"<dv:planetCandidate ([^>]*)>", p)
        c = dict(re.findall(r'(\w+)="([^"]*)"', c.group(1))) if c else {}
        ms = re.search(r"<dv:msTicCentroidOffsets>(.*?)</dv:msTicCentroidOffsets>", p, re.S)
        ms = ms.group(1) if ms else ""
        o.append(
            dict(
                tic=int(re.search(r"-(\d{16})-", k).group(1)),
                run=re.search(r"-(s\d{4}-s\d{4})-", k).group(1),
                star_toi=toi.group(1) if toi else None,
                toi=a.group(1) if a else None,
                P=par(f, "orbitalPeriodDays"),
                T0=par(f, "transitEpochBtjd"),
                dep=par(f, "transitDepthPpm"),
                dur=par(f, "transitDurationHours"),
                rp=par(f, "planetRadiusEarthRadii"),
                mes=float(c.get("maxMultipleEventSigma", "nan")),
                nt=int(c.get("expectedTransitCount", "0")),
                eb=c.get("suspectedEclipsingBinary"),
                Ptce=float(c.get("orbitalPeriodInDays", "nan")),
                Ttce=float(c.get("epochTjd", "nan")),
                oe=val(p, "oddEvenTransitDepthComparisonStatistic", "significance"),
                off=val(ms, "meanSkyOffset"),
                offe=val(ms, "meanSkyOffset", "uncertainty"),
            )
        )
    return o


def work(ks):
    S = requests.Session()
    o = []
    for k in ks:
        for a in range(4):
            try:
                r = S.get(B + k, timeout=60)
                r.raise_for_status()
                o += parse(k, r.text)
                break
            except requests.RequestException:
                pass
            except Exception as e:
                print(k, repr(e))
                break
        else:
            print("not downloaded", k)
    return o


if __name__ == "__main__":
    d = pd.read_parquet("data/dv.parquet")
    K = d[d.kind == "dvr"].key.tolist()
    ch = [K[i::480] for i in range(480)]
    with cf.ProcessPoolExecutor(16) as ex:
        r = [x for o in ex.map(work, ch) for x in o]
    t = pd.DataFrame(r)
    t.to_parquet("data/tce.parquet")
    print(
        len(t),
        t.tic.nunique(),
        "stars with TOI",
        t[t.star_toi.notna()].tic.nunique(),
        "TOIs",
        t.toi.nunique(),
    )
    print(t.isna().mean().round(2).to_dict())
