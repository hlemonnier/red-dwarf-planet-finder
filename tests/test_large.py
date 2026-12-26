"""The numbers published for the search of the FGK stars come out of the tables in results/large/."""

import hashlib
import pathlib

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).parents[1]
FROZEN = ROOT / "docs/frozen/large"


def table(name):
    return pd.read_csv(ROOT / f"results/large/{name}.csv")


@pytest.mark.parametrize("line", (FROZEN / "SHA256SUMS").read_text().splitlines())
def test_code_that_ran_is_kept(line):
    digest, name = line.split()
    assert hashlib.sha256((FROZEN / name).read_bytes()).hexdigest() == digest


def test_plan_is_the_one_written_before_the_search():
    """the hash of the plan was taken before the search; the amendments follow it"""
    plan = (ROOT / "docs/plan_large.md").read_text().split("---\n# Amendment 1")[0].rstrip("\n") + "\n"
    digest = hashlib.sha256(plan.encode()).hexdigest()
    assert f"{digest}  plan_large.md" in (FROZEN / "hashes_at_the_start.txt").read_text()


@pytest.mark.parametrize(
    "false_alarms,found",
    [
        (0.05, {"network": 0.581, "Gaussian process": 0.514, "3-day median": 0.399, "12-hour median": 0.382}),
        (0.01, {"network": 0.422, "Gaussian process": 0.334, "3-day median": 0.331, "12-hour median": 0.297}),
    ],
)
def test_recovery_on_296_stars(false_alarms, found):
    s = table("injection_stars").query("test == 'A'")
    z, j = (
        s.pivot(index="tic", columns="method", values=f"strength_{k}").dropna()
        for k in ("without_planet", "of_planet")
    )
    assert len(z) == 296
    rate = (j > z.quantile(1 - false_alarms)).mean()
    assert rate.to_dict() == pytest.approx(found, abs=6e-4)


def test_funnel_follows_from_the_unlisted_signals():
    u, f = table("unlisted"), table("funnel").set_index("step").number
    assert len(u) == f["on no official list"]
    assert u.verdict.str.startswith("candidate").sum() == f["candidates left after the checks"]
    left = u[(u.unread_p < 1 / 1500) & ~u.detail.isin(["tables", "JSON files"])]
    assert len(left) == f["reappear in unread sectors"]
    passes = (left.unread_gain >= 1.5) & (left.unread_depth_diff_sigma.abs() < 3)
    assert passes.sum() == f["pass the three limits of the unread test"]
    assert len(table("recovered_planets")) == f["of these, confirmed planets"]


def test_listed_and_weaker_signals_on_unread_sectors():
    k, w = table("unread_listed"), table("weak_reappear")
    assert (k.unread_p.notna().sum(), k.passes.sum()) == (70, 22)
    assert (len(w), (~w.on_a_list).sum()) == (109, 41)
    # shuffles with the transits of the signal left in, the limit of check 10
    s = table("shuffles").query("own_transits == 'kept'")
    assert (s.shuffles == 1000).all()
    assert np.isin(233711812, s.tic[s.as_strong > 10])
