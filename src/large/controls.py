"""Draws the controls of the checks: confirmed planets and known false positives that the search around Sun-like stars found by itself.

Pool: signals that pass the automatic rules (before any pixel test), S from 7 to 13, whose star and period (within 0.4%) match a line of
the official TOI list, one signal per star. usage: controls.py -> results/large/controls_draw.csv"""

import paths
import pandas as pd

SEED = 20261226
DISPOSITIONS = {"planet": ("CP", "KP"), "impostor": ("FP", "FA")}
NUMBER = {"planet": 24, "impostor": 12}

s = pd.read_parquet(paths.DATA + "after_rules.parquet")
s = s[(s.S >= 7) & (s.S < 13)].reset_index(drop=True)
toi = pd.read_parquet(paths.DATA + "official.parquet")
toi = toi[toi.source.str.startswith("ExoFOP TOI")][["tic", "name", "P", "disposition"]]
m = s.reset_index().merge(toi.rename(columns={"P": "official_period"}), on="tic")
m = m[(m.official_period / m.P - 1).abs() < 0.004]
m = m.sort_values(["S", "tic"], ascending=[False, True]).drop_duplicates("index").drop_duplicates("tic")
out = []
for kind, names in DISPOSITIONS.items():
    pool = m[m.disposition.isin(names)].sort_values("tic")
    print(kind, len(pool), "in the pool")
    out.append(pool.sample(NUMBER[kind], random_state=SEED).assign(kind=kind))
d = pd.concat(out)[
    ["kind", "tic", "name", "disposition", "P", "official_period", "ep", "d", "S", "score", "nt"]
]
d.to_csv(paths.RESULTS + "controls_draw.csv", index=False)
print(d.to_string(index=False))
