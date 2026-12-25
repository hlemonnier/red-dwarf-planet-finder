"""The verdicts follow from the checks by the rules of docs/vetting_plan.md, and only our own survivors go in the ExoFOP file."""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def table(name):
    return pd.read_csv(ROOT / f"results/ruleout/{name}.csv").set_index("tic")


def checks(t):
    return t[[c for c in t if c[0].isdigit()]]


@pytest.mark.parametrize("name", ["verdicts", "controls"])
def test_verdicts_follow_from_the_checks(name):
    t = table(name)
    failed = (checks(t) == "fail").any(axis=1)
    seen_again = t["3 unseen data"] == "pass"
    expected = np.select([failed, seen_again], ["rejected", "survivor"], "unproven")
    assert t.verdict.tolist() == expected.tolist()


def test_limits_are_those_of_the_plan():
    t = table("verdicts")
    assert ((t.shuffle_p > 0.01) == (t["10 chance"] == "fail")).all()
    assert (((t.fpp > 0.5) | (t.nfpp > 0.1)) == (t["11 odds"] == "fail")).all()
    assert (((t.odd_even_sigma > 3) | (t.second_dip_sigma > 4)) == (t["8 two stars"] == "fail")).all()
    tested = t.unseen_p.notna()
    passed = (t.unseen_p <= 0.01) & (t.unseen_depth_diff_sigma.abs() <= 3)
    assert (passed == (t["3 unseen data"] == "pass"))[tested].all()


def test_controls_are_complete():
    c = table("controls")
    assert c.kind.value_counts().to_dict() == {"planet": 24, "impostor": 12}
    assert not (checks(c) == "running").any(axis=None)


def test_exofop_file_has_only_our_survivors():
    sys.path.insert(0, str(ROOT / "src/ruleout"))
    import exofop

    rows = list(exofop.rows())
    saved = (ROOT / exofop.OUT).read_text().splitlines()
    assert saved[1:] == ["|".join(r[c] for c in exofop.COLUMNS) for r in rows]
    posted = table("already_posted")
    claimed = set(posted.index[posted.what.str.startswith("candidate")])
    t = table("verdicts")
    ours = set(t.index[t.verdict == "survivor"]) - claimed
    assert {r["target"] for r in rows} == {f"TIC{i}.01" for i in ours}
