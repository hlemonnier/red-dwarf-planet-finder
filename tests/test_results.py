"""The published numbers come out of the tables in data/."""

import pathlib
import pandas as pd
import pytest

import candidates, figures, fine_grid, score

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_recovery_at_5_percent():
    _, total = figures.recovery()
    assert total.round(3).to_dict() == {"gp": 0.410, "med": 0.327, "net": 0.468}


def test_closer_periods():
    c = fine_grid.compare(boot=10).query("false_alarms == 0.05").set_index(["method", "periods"])
    assert c.loc[("net", "all"), ["stars", "frozen", "fine"]].round(3).tolist() == [500, 0.454, 0.460]
    assert c.loc[("gp", "all"), ["frozen", "fine"]].round(3).tolist() == [0.398, 0.392]
    assert c.loc[("net", "above 10 days"), ["frozen", "fine"]].round(3).tolist() == [0.275, 0.312]
    assert c.loc[("gp", "above 10 days"), ["frozen", "fine"]].round(3).tolist() == [0.217, 0.275]


def test_known_candidates_tie():
    k = pd.read_parquet("data/known.parquet")
    assert len(k) == 272
    assert {m: int((k[m] > t).sum()) for m, t in score.limits().items()} == {
        "net": 257,
        "gp": 257,
        "med": 234,
    }


def test_candidate_table_is_up_to_date():
    new = candidates.table().reset_index(drop=True)
    old = pd.read_csv("results/candidates_22.csv", keep_default_na=False, na_values=[""])
    old["reported_in"] = old.reported_in.fillna("")
    pd.testing.assert_frame_equal(new, old, check_dtype=False)
    assert new.status.value_counts().tolist() == [16, 6]
