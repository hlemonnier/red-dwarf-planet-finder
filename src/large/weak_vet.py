"""Weaker signals that reappear in unread sectors: lists, automatic rules, shape and pixels.

usage: weak_vet.py -> tables/weak_hits.parquet (all that reappear), tables/weak_vet.parquet (those on no list, measured)"""

import os, concurrent.futures as cf

os.environ["OMP_NUM_THREADS"] = os.environ["NUMBA_NUM_THREADS"] = "1"
import paths
import pandas as pd, pixel_test, reported, select_rules, shape, star_data, vetrun

V = paths.DATA + "weak"
CHANCE, GAIN, DEPTH = 1 / 1500, 1.5, 3  # limits of amendment 6


def hits():
    """signals that reappear, with the lists on which they stand"""
    w = pd.read_parquet(paths.TABLES + "weak.parquet")
    u = pd.read_parquet(paths.TABLES + "unread_weak.parquet")
    u = u[["tic", "P", "in_z", "in_dep", "un_z", "un_dep", "un_err", "p", "v", "vmax", "diff"]]
    q = u[u.p < CHANCE].merge(w, on=["tic", "P"]).reset_index(drop=True)
    q["gain"] = q.v / q.vmax
    q["ok"] = (q.gain >= GAIN) & (q["diff"].abs() < DEPTH)
    q = pixel_test.listed(q)
    q["key"] = pixel_test.key(q)
    m = reported.look(q)
    q["others"] = q.key.map(m.groupby("key").source.agg(lambda s: "; ".join(sorted(set(map(str, s))))[:200]))
    q["on_a_list"] = q.official | q.near | q.others.notna()
    return q


if __name__ == "__main__":
    q = hits()
    q.to_parquet(paths.TABLES + "weak_hits.parquet")
    print(len(q), "reappear,", q.ok.sum(), "pass the limits,", (~q.on_a_list).sum(), "on no list")
    q = q[~q.on_a_list]
    star_data.get(q.tic, V)
    T = pd.read_parquet(paths.STARS).set_index("tic")
    v = [vetrun.shard(V, i, T, 0.0, extra=x) for i, x in q.groupby(q.tic % 2)]
    v = pd.concat(v, ignore_index=True)
    if "err" in v:
        print("not measurable:", v[v.err.notna()][["tic", "P", "err"]].to_string())
        v = v[v.err.isna()]
    v = select_rules.rules(v.reset_index(drop=True))
    v["why"] = shape.why(v)
    with cf.ThreadPoolExecutor(4) as ex:
        p = pd.DataFrame(list(ex.map(vetrun.pix, pixel_test.jobs(v, 5))))
    v = v.merge(p, on=["tic", "P"], how="left")
    v["pixr"] = pixel_test.objection(v)
    v = v.merge(q[["tic", "P", "p", "gain", "diff", "un_z", "ok"]], on=["tic", "P"], how="left")
    v.to_parquet(paths.TABLES + "weak_vet.parquet")
    c = ["tic", "P", "S", "dep", "rp", "nt", "reason", "why", "pixr", "un_z", "gain", "diff", "ok"]
    print(v.sort_values("gain", ascending=False)[c].round(4).to_string())
