"""The signals of the Sun-like stars that go through the checks. SEARCH=large signals_large.py, then fetch.py, shares.py and vetted.py."""

import paths
import pandas as pd, stars

COLUMNS = "tic P ep d S score nt kind".split()
s = pd.read_parquet(stars.FOLDER + "signals_search.parquet").reset_index(drop=True)  # what the search gave
s["kind"] = paths.NEW
twins = s[s.tic == 806647328]
s.loc[twins.index[twins.P.round(2).isin([2.86, 6.83])], "kind"] = "listed"  # public before (ExoMiner++ 2.0)
# found on the same star once its three other signals were removed
closer = twins.iloc[:1].assign(P=2.33718, ep=2599.196, d=2, S=6.918, score=6.918, nt=67, kind=paths.NEW)
s = pd.concat([s, closer], ignore_index=True)
s["d"] = s.d.astype(int)
s.to_parquet(paths.SIGNALS)
s.drop_duplicates("tic").drop(columns=COLUMNS[1:]).to_parquet(stars.TARGETS)
print(s[COLUMNS].to_string())
