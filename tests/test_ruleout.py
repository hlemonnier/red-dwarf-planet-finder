"""The verdicts follow from the checks by the rules of docs/vetting_plan.md, and only our own survivors go in the ExoFOP file."""

import pathlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)


SEARCHES = ["ruleout", "ruleout_large"]  # red dwarfs, FGK stars


def table(name, folder="ruleout"):
    return pd.read_csv(ROOT / f"results/{folder}/{name}.csv").set_index("tic")


def checks(t):
    return t[[c for c in t if c[0].isdigit()]]


@pytest.mark.parametrize("folder", SEARCHES)
@pytest.mark.parametrize("name", ["verdicts", "controls"])
def test_verdicts_follow_from_the_checks(name, folder):
    t = table(name, folder)
    assert not (checks(t) == "running").any(axis=None)
    failed = (checks(t) == "fail").any(axis=1)
    seen_again = t["3 unseen data"] == "pass"
    expected = np.select([failed, seen_again], ["rejected", "survivor"], "unproven")
    assert t.verdict.tolist() == expected.tolist()


@pytest.mark.parametrize("folder", SEARCHES)
def test_limits_are_those_of_the_plan(folder):
    t = table("verdicts", folder)
    assert ((t.shuffle_p > 0.01) == (t["10 chance"] == "fail")).all()
    assert (((t.fpp_after > 0.5) | (t.nfpp_after > 0.1)) == (t["11 odds"] == "fail")).all()
    assert (((t.fpp > 0.5) | (t.nfpp > 0.1)) == (t["odds as first written"] == "fail")).all()
    assert (((t.odd_even_sigma > 3) | (t.second_dip_sigma > 4)) == (t["8 two stars"] == "fail")).all()
    tested = t.unseen_p.notna()
    passed = (t.unseen_p <= 0.01) & (t.unseen_depth_diff_sigma.abs() <= 3)
    assert (passed == (t["3 unseen data"] == "pass"))[tested].all()


@pytest.mark.parametrize("folder", SEARCHES)
def test_controls_are_complete(folder):
    assert table("controls", folder).kind.value_counts().to_dict() == {"planet": 24, "impostor": 12}


def test_exofop_file_has_only_our_survivors(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src/ruleout"))
    import exofop

    rows = [r for s in exofop.SEARCHES for r in exofop.rows(*s)]
    saved = (ROOT / exofop.OUT).read_text().splitlines()
    assert saved[1:] == ["|".join(r[c] for c in exofop.COLUMNS) for r in rows]
    ours = []
    for folder in SEARCHES:
        t, posted = table("verdicts", folder), table("already_posted", folder)
        posted = posted[posted.what.str.startswith("candidate")]
        for tic, x in t[t.verdict == "survivor"].iterrows():
            others = posted.period_d[posted.index == tic]
            if not (abs(others / x.period_d - 1) < 0.002).any():
                ours.append((f"TIC{tic}.01", round(x.period_d, 2)))
    assert sorted((r["target"], round(float(r["period"]), 2)) for r in rows) == sorted(ours)


@pytest.mark.parametrize("folder", SEARCHES)
def test_gaia_checks_follow_the_plan(folder):
    n, s = table("neighbours", folder), pd.read_csv(ROOT / f"results/{folder}/speeds.csv")
    cleared = (n["during_transit"] > 0) & (n["eclipse_excluded_sigma"] >= 3)
    assert (cleared == (n["12 neighbours"] == "cleared")).all()
    # Gaia lists no orbit at the period of any signal, so only the speeds can fail
    heavy = (s.K_sigma > 4) & (s.companion_jupiters > 13)
    assert (heavy == (s["13 companion"] == "fail")).all()
    assert (s.speeds.lt(8) == (s["13 companion"] == "not tested")).all()


def test_neighbours_count_in_full(monkeypatch):
    """TRICERATOPS 1.1.0 rates a neighbour too low by its share of the light. A star that explains the dip as well as the target,
    with the same odds beforehand, must come out as likely as the target, however faint it is."""
    monkeypatch.syspath_prepend(str(ROOT / "src/ruleout"))
    priors = types.ModuleType("triceratops.priors")
    priors.lnprior_Porb_planet = lambda P, flat: np.log(0.2)
    priors.lnprior_Porb_binary = lambda P: np.log(0.1)
    monkeypatch.setitem(sys.modules, "triceratops", types.ModuleType("triceratops"))
    monkeypatch.setitem(sys.modules, "triceratops.priors", priors)
    import odds

    share = np.array([0.98, 0.02])
    t = types.SimpleNamespace(
        stars=pd.DataFrame(dict(ID=[1, 2], fluxratio=share)),
        probs=pd.DataFrame(dict(ID=[1, 1, 2], scenario=["TP", "EB", "NTP"])),
        lnZ=np.log(share[[0, 0, 1]]) - 500,  # equal chi-square: only the share of light tells them apart
    )
    assert odds.probabilities(t, 3.0, right=False) == pytest.approx(share[[0, 0, 1]] / share[[0, 0, 1]].sum())
    assert odds.probabilities(t, 3.0) == pytest.approx([0.4, 0.2, 0.4])


@pytest.fixture
def hidden(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src/ruleout"))
    import hidden

    return hidden


def test_companion_follows_kepler(hidden):
    a, e, n = 2.0, 0.6, 2 * np.pi / 3
    o = (a, e, np.sqrt(1 - e * e), n, 0.4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)  # seen from above
    t = np.linspace(0, 3, 2001)
    x, y = np.array([hidden.place(o, u)[:2] for u in t]).T
    r = np.hypot(x, y)
    assert r.min() == pytest.approx(a * (1 - e), rel=1e-4)
    assert r.max() == pytest.approx(a * (1 + e), rel=1e-4)
    area = x[:-1] * y[1:] - x[1:] * y[:-1]
    assert area.std() / area.mean() < 1e-3  # equal areas in equal times


def test_fit_finds_a_pull_and_only_a_real_one(hidden):
    rng = np.random.default_rng(1)
    transit = np.repeat(np.arange(120), 9)
    t, angle, factor = rng.uniform(-2.6, 2.6, 120), rng.uniform(0, 360, 120), rng.uniform(-0.7, 0.7, 120)
    d = pd.DataFrame(dict(transit=transit, t=t[transit], angle=angle[transit], factor=factor[transit]))
    d["colour"], d["e"] = rng.normal(0, 3, len(d)), 0.1
    straight = hidden.design(d, 0) @ [0.3, -0.2, 40, 100, -200, 0.01]
    noise = rng.normal(0, 0.11, len(d)) + rng.normal(0, 0.05, 120)[transit]
    pull = hidden.design(d, 1)[:, 6:] @ [-0.07, 0.01]
    for signal, low, high in ((0, -1, 14), (pull, 60, np.inf)):
        d["w"] = straight + noise + signal
        b, s, bent, _ = hidden.fit(d, 1)
        gain = hidden.fit(d, 0)[2] - bent
        assert low < gain < high
    assert np.abs((b[6:] - [-0.07, 0.01]) / s[6:]).max() < 4
