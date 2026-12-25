"""The signals that go through the checks: the nine, and the two groups of controls. Needs the official TOI list (data/cat/toi.csv)."""

import paths
import pandas as pd

D = "data/"
p2 = pd.read_parquet(D + "pass2.parquet")
fin = pd.read_parquet(D + "final22.parquet")
fit = pd.read_parquet(D + "fit.parquet")
toi = pd.read_csv(D + "cat/toi.csv", comment="#").rename(
    columns={"TIC ID": "tic", "TFOPWG Disposition": "disp", "Period (days)": "Pt"}
)
NINE = {
    257433294: 5.345,
    257484286: 6.195,
    239585318: 1.984,
    220473814: 4.879,
    96202086: 15.795,
    92350382: 12.881,
    155565608: 3.904,
    27305542: 2.142,
    34518642: 1.168,
}
r = []
for x in p2.itertuples():
    if x.tic in NINE and abs(x.P / NINE[x.tic] - 1) < 0.004:
        k = "nine"
    else:
        c = toi[(toi.tic == x.tic) & ((toi.Pt / x.P - 1).abs() < 0.004)]
        if not len(c):
            continue
        q = c.disp.iloc[0]
        if q in ("FP", "FA"):
            k = "impostor"
        elif q in ("CP", "KP") and 6.5 < x.score < 13:
            k = "planet"
        else:
            continue
    r.append((x.tic, x.P, x.ep, int(x.d), x.S, x.score, x.nt, k))
s = pd.DataFrame(r, columns="tic P ep d S score nt kind".split())
S = pd.read_parquet("data/targets.parquet").set_index("tic")
s = s.join(S, on="tic")
s.to_parquet(paths.SIGNALS)
print(s.kind.value_counts())
print(
    s[s.kind == "nine"][["tic", "P", "ep", "d", "S", "score", "nt", "TESSMAG", "PMRA", "PMDEC"]].to_string()
)
