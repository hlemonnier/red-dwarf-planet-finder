"""All the checks on one table, with the limits written in docs/vetting_plan.md, and the verdict of each signal."""

import json, os
import paths
import numpy as np, pandas as pd, stars

OUT = paths.WORK + "out/"


def shuffles():
    """how many of 1000 shuffled light curves reach the score of each signal, its own transits left in"""
    if stars.LARGE:  # made by src/large/shuffle.py
        q = pd.read_csv("results/large/shuffles.csv").query("own_transits == 'kept' and shuffles == 1000")
        # A missing peak can never count as zero exceedances.
        q = q[np.isfinite(q.S) & q.as_strong.between(0, 1000)]
        return pd.Series(q.as_strong.values, [paths.name(t, p) for t, p in zip(q.tic, q.period_d)])
    s = pd.read_parquet(paths.SIGNALS)
    s["name"] = [paths.name(t, p) for t, p in zip(s.tic, s.P)]
    counts = {}
    for x in s.itertuples():
        f = f"{OUT}shuf_{x.name}.parquet"
        if not os.path.exists(f):
            continue
        q = pd.read_parquet(f)
        # This check is defined for the 1,000 distinct, numbered trials in the plan.
        if (
            len(q) == 1000
            and np.array_equal(np.sort(q.j), np.arange(1000))
            and (q.tic == x.tic).all()
            and np.isfinite(q.S).all()
            and np.isfinite(x.score)
        ):
            counts[x.name] = int((q.S >= x.score).sum())
    return pd.Series(counts, dtype=int)


def table(kind=paths.NEW):
    """the new signals, or a group of controls ("planet", "impostor"), for which checks 2, 9, 10 and 12 were not made"""
    new = kind in paths.CHECKED
    s = pd.read_parquet(paths.SIGNALS)
    s = s[s.kind == kind]
    read = lambda f: pd.read_parquet(f"{OUT}{f}.parquet")
    index = lambda d: d[d.kind == kind].set_index(["tic", "P"])
    un, raw, tr = index(read(f"unseen_{kind}")), index(read(f"raw_{kind}")), index(read("single_transits"))
    speeds = pd.read_csv(paths.RESULTS + "speeds.csv").set_index("signal")
    star = pd.read_pickle(f"{OUT}star_{kind}.pkl")
    if new:
        named = lambda d: d.set_index(pd.Index([paths.name(t, p) for t, p in zip(d.tic, d.P)]))
        posted = named(pd.read_csv(paths.RESULTS + "already_posted.csv").rename(columns={"period_d": "P"}))
        mix, bg, plates = named(read("mixes")), named(read("bg")), read("plates")
        dip = named(read("second_dip").query("data != 'as is'"))
        dims = named(pd.read_csv(paths.RESULTS + "neighbours.csv"))
    rows = []
    for x in s.itertuples():
        tic, key, name = x.tic, (x.tic, x.P), paths.name(x.tic, x.P)
        r = dict(tic=tic, period_d=x.P, score=x.score)
        if new:
            r["posted_by"] = posted.who.get(name, "")
            # a star that others looked at and set aside, or a raw peak of their search, is still not posted by them
            r["posted_as_candidate"] = posted.what.get(name, "").startswith("candidate")
            r["2 mix"] = "fail" if name in mix.index and mix.fail[name] else "pass"
        u = un.loc[key]
        r.update(
            unseen_snr=u.un_S,
            unseen_snr_expected=u.un_exp,
            unseen_p=u.un_p,
            unseen_depth_diff_sigma=u["diff"],
        )
        if np.isnan(u.un_S):
            r["3 unseen data"] = "no data"
        elif u.un_p <= 0.01 and abs(u["diff"]) <= 3:
            r["3 unseen data"] = "pass"
        else:
            r["3 unseen data"] = (
                "fail" if (u.un_p > 0.05 and u.un_exp > 4) or abs(u["diff"]) > 3 else "undecided"
            )
        r["4 raw brightness"] = "fail" if raw.fail[key] else "pass"
        c = star[name]
        c = c[(c.need < 1.5) & (c.sep < 205)]
        far, near = c[c.sep > 10], c[c.sep <= 10]
        best = c.sort_values("dchi").iloc[0]
        r.update(
            closest_star_arcsec=c.sep.min(),
            least_excluded_sigma=c.z_star.min(),
            beyond_10_sigma=far.z_star.min(),
        )
        r["one_star_within_10_arcsec_possible"] = bool((near.z_star < 3).any())
        if best.dchi < 0 and best.z_target < -2:
            r["5 which star"] = "fail"
        else:
            r["5 which star"] = "pass" if not (far.z_star < 3).any() else "undecided"
        t = tr.loc[key]
        r["6 transit by transit"] = (
            "fail" if (t.n >= 5 and t.big > 0.5) or t.chi_p < 0.01 or t.half_sig > 3 else "pass"
        )
        r["7 instrument"] = "fail" if t.ratio < 0.75 else "pass"
        second = dip.S[name] if new and name in dip.index else t.sec_S
        r.update(odd_even_sigma=t.oe_sig, second_dip_sigma=second)
        r["8 two stars"] = "fail" if t.oe_sig > 3 or second > 4 else "pass"
        if new:
            for k in ("ruwe", "speed_scatter_km_s", "heaviest_companion_jupiters"):
                r[k] = bg[k][name]
            r["moved_arcsec"] = plates[plates.tic == tic].moved.max()
            # the pictures were judged by eye: plates.png
            r["9 background star"] = "pass" if r["moved_arcsec"] >= 4 else "not tested"
            r["10 chance"] = "running" if kind == paths.NEW else "not tested"
            if name in (k := shuffles()).index:
                r.update(shuffles_as_strong=int(k[name]), shuffle_p=k[name] / 1000)
                r["10 chance"] = "fail" if r["shuffle_p"] > 0.01 else "pass"
        f = f"{OUT}odds_{name}.json"
        r["11 odds"] = "running"
        if os.path.exists(f):
            q = json.load(open(f))["odds"]
            a, b = q["all neighbours"], q["after the pixel test and Gaia"]
            r.update(
                fpp=np.mean(a["FPP"]),
                nfpp=np.mean(a["NFPP"]),
                fpp_after=np.mean(b["FPP"]),
                nfpp_after=np.mean(b["NFPP"]),
            )
            # the rule of 2026-12-28 (end of docs/vetting_plan.md), and the first one, which counts every neighbour
            too_high = lambda p, near: "fail" if p > 0.5 or near > 0.1 else "pass"
            r["11 odds"] = too_high(r["fpp_after"], r["nfpp_after"])
            r["odds as first written"] = too_high(r["fpp"], r["nfpp"])
        # with hidden.py, or with the companion that Gaia shows; written after the checks: no verdict depends on it
        pair, f = f"{OUT}odds_pair_{name}.json", f"{OUT}odds_gaia_{name}.json"
        if os.path.exists(f := pair if os.path.exists(pair) else f):
            (q,) = json.load(open(f))["odds"].values()
            r.update(fpp_dr4=np.mean(q["FPP"]), fpp_dr4_err=np.std(q["FPP"]), nfpp_dr4=np.mean(q["NFPP"]))
        if new:
            c = dims[dims.index == name]["12 neighbours"]
            # nothing left to test when check 5 excludes every other star
            r["12 neighbours"] = (
                "fail" if (c == "fail").any() else "undecided" if (c == "possible").any() else "pass"
            )
        v = speeds.loc[name]
        r.update(
            dr4_ruwe=v.ruwe,
            speeds=v.speeds,
            speed_K_sigma=v.K_sigma,
            heaviest_companion_dr4_jupiters=v.heaviest_jupiters,
        )
        r["13 companion"] = v["13 companion"]
        checks = [v for k, v in r.items() if k[0].isdigit()]
        if "fail" in checks:
            r["verdict"] = "rejected"
        elif "running" in checks:
            r["verdict"] = "running"
        else:
            r["verdict"] = "survivor" if r["3 unseen data"] == "pass" else "unproven"
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = pd.concat([table(k) for k in paths.CHECKED])
    t.to_csv(paths.RESULTS + "verdicts.csv", index=False, float_format="%.5g")
    print(t.set_index("tic").T.to_string())
    if not os.path.exists(f"{OUT}unseen_planet.parquet"):
        raise SystemExit("the checks of the controls have not been run here")
    c = pd.concat([table(k).assign(kind=k) for k in ("planet", "impostor")])
    c.to_csv(paths.RESULTS + "controls.csv", index=False, float_format="%.5g")
    for k in [k for k in c if k[0].isdigit()]:
        print(k, c.groupby("kind")[k].value_counts().unstack(0, fill_value=0).to_dict())
    print(c[["kind", "tic", "period_d"] + [k for k in c if k[0].isdigit()] + ["verdict"]].to_string())
