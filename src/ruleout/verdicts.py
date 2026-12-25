"""All the checks on one table, with the limits written in docs/vetting_plan.md, and the verdict of each signal."""

import json, os
import paths
import numpy as np, pandas as pd

OUT = paths.WORK + "out/"


def table(kind="nine"):
    """the nine signals, or a group of controls ("planet", "impostor"), for which checks 2, 9, 10 and 12 were not made"""
    nine = kind == "nine"
    s = pd.read_parquet(paths.SIGNALS)
    s = s[s.kind == kind]
    read = lambda f: pd.read_parquet(f"{OUT}{f}.parquet")
    index = lambda d: d[d.kind == kind].set_index(["tic", "P"])
    un, raw, tr = index(read(f"unseen_{kind}")), index(read(f"raw_{kind}")), index(read("single_transits"))
    speeds = pd.read_csv(paths.RESULTS + "speeds.csv").set_index("signal")
    star = pd.read_pickle(f"{OUT}star_{kind}.pkl")
    if nine:
        posted = pd.read_csv(paths.RESULTS + "already_posted.csv").set_index("tic")
        mix, bg, plates = read("mixes").set_index("tic"), read("bg").set_index("tic"), read("plates")
        dip = read("second_dip").query("data != 'as is'").set_index("tic")
        dims = pd.read_csv(paths.RESULTS + "neighbours.csv")
    rows = []
    for x in s.itertuples():
        tic, key = x.tic, (x.tic, x.P)
        r = dict(tic=tic, period_d=x.P, score=x.score)
        if nine:
            r["posted_by"] = posted.who.get(tic, "")
            r["2 mix"] = "fail" if tic in mix.index and mix.fail[tic] else "pass"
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
        c = star[paths.name(tic, x.P)]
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
        second = dip.S[tic] if nine and tic in dip.index else t.sec_S
        r.update(odd_even_sigma=t.oe_sig, second_dip_sigma=second)
        r["8 two stars"] = "fail" if t.oe_sig > 3 or second > 4 else "pass"
        if nine:
            for k in ("ruwe", "speed_scatter_km_s", "heaviest_companion_jupiters"):
                r[k] = bg[k][tic]
            r["moved_arcsec"] = plates[plates.tic == tic].moved.max()
            # the pictures were judged by eye: results/ruleout/plates.png
            r["9 background star"] = "pass" if r["moved_arcsec"] >= 4 else "not tested"
            f = f"{OUT}shuf_{tic}.parquet"
            r["10 chance"] = "running"
            if os.path.exists(f) and len(q := pd.read_parquet(f)) >= 1000:
                r.update(shuffles_as_strong=int((q.S >= x.score).sum()), shuffle_p=(q.S >= x.score).mean())
                r["10 chance"] = "fail" if r["shuffle_p"] > 0.01 else "pass"
        f = f"{OUT}odds_{paths.name(tic, x.P)}.json"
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
            r["11 odds"] = "fail" if r["fpp"] > 0.5 or r["nfpp"] > 0.1 else "pass"
        f = f"{OUT}odds_gaia_{paths.name(tic, x.P)}.json"
        if os.path.exists(f):  # with hidden.py, written after the checks: no verdict depends on it
            (q,) = json.load(open(f))["odds"].values()
            r.update(fpp_dr4=np.mean(q["FPP"]), fpp_dr4_err=np.std(q["FPP"]), nfpp_dr4=np.mean(q["NFPP"]))
        if nine:
            c = dims[dims.tic == tic]["12 neighbours"]
            # nothing left to test when check 5 excludes every other star
            r["12 neighbours"] = (
                "fail" if (c == "fail").any() else "undecided" if (c == "possible").any() else "pass"
            )
        v = speeds.loc[paths.name(tic, x.P)]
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
    t = table()
    t.to_csv(paths.RESULTS + "verdicts.csv", index=False, float_format="%.5g")
    print(t.set_index("tic").T.to_string())
    c = pd.concat([table(k).assign(kind=k) for k in ("planet", "impostor")])
    c.to_csv(paths.RESULTS + "controls.csv", index=False, float_format="%.5g")
    for k in [k for k in c if k[0].isdigit()]:
        print(k, c.groupby("kind")[k].value_counts().unstack(0, fill_value=0).to_dict())
    print(c[["kind", "tic", "period_d"] + [k for k in c if k[0].isdigit()] + ["verdict"]].to_string())
