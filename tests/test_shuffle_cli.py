"""Check the FGK shuffle job with a deterministic period finder, without the full survey."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
SCRIPT = SRC / "large" / "shuffle.py"

# Drive the command's job selection, ordering, cached rows and CSV output. A fixed
# peak keeps the period finder and child processes out of this accounting check.
DRIVER = """
import os, runpy, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
import paths, fold2
with patch("concurrent.futures.ProcessPoolExecutor", ThreadPoolExecutor), patch.object(
    fold2, "find", return_value=(np.array([[float(os.getenv("SCORE","10")), float(os.getenv("PERIOD","2"))]]), [])
):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""


def fgk_files(tmp_path, full_survey=True):
    data = tmp_path / "data" / "large"
    results = tmp_path / "results" / "large"
    results.mkdir(parents=True)
    evidence = data / ("evidence" if full_survey else "ruleout/out")
    evidence.mkdir(parents=True)
    (results / "signals.csv").write_text(
        "tic,period_d,date_btjd,duration_index,group,S_search,removed_first\n42,2.0,1700,2,seven,10,\n"
    )
    table = pd.DataFrame({"tic": [42], "RADIUS": [1.0], "TEFF": [5800.0], "LOGG": [4.4]})
    table.to_parquet(data / ("stars.parquet" if full_survey else "targets.parquet"))
    a = np.ones((1, 9, 4200))
    np.savez(evidence / "ab_42.npz", A=a, B=a, t0=np.array([1700.0]))

    return data, results, evidence


def fgk_run(tmp_path, count, **settings):
    return subprocess.run(
        [sys.executable, "-c", DRIVER, str(SCRIPT), str(count), "1"],
        env={**os.environ, **settings},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=60,
    )


@pytest.mark.parametrize("full_survey", [True, False])
def test_shuffle_uses_the_requested_count_even_with_a_longer_cache(tmp_path, full_survey):
    data, results, _ = fgk_files(tmp_path, full_survey)
    for count in (7, 3):
        result = fgk_run(tmp_path, count)
        assert result.returncode == 0, result.stderr
        rows = pd.read_csv(results / "shuffles.csv")
        assert rows.own_transits.tolist() == ["kept", "removed"]
        assert rows.shuffles.tolist() == [count, count]
        assert rows.as_strong.tolist() == [count, count]
    assert len(pd.read_parquet(data / "shuffles" / "42_2.000_kept.parquet")) == 7


@pytest.mark.parametrize("change", ["evidence", "catalogue", "duplicate_draw"])
def test_fgk_results_cannot_mix_inputs_or_count_duplicates(tmp_path, change):
    data, results, evidence = fgk_files(tmp_path)
    first = fgk_run(tmp_path, 3)
    assert first.returncode == 0, first.stderr
    if change == "evidence":
        a = np.full((1, 9, 4200), 2.0)
        np.savez(evidence / "ab_42.npz", A=a, B=a, t0=np.array([1700.0]))
    elif change == "catalogue":
        source = data / "stars.parquet"
        pd.read_parquet(source).assign(RADIUS=1.5).to_parquet(source)
    else:
        for path in (data / "shuffles").glob("*.parquet"):
            pd.read_parquet(path).assign(shuffle=0).to_parquet(path)
    second = fgk_run(tmp_path, 3, SCORE="20")
    assert second.returncode == 0, second.stderr
    rows = pd.read_csv(results / "shuffles.csv")
    assert rows.S.tolist() == rows.best.tolist() == [20.0, 20.0]
    assert rows.as_strong.tolist() == [3, 3]


def test_missing_period_cannot_be_reported_as_zero_exceedances(tmp_path):
    _, results, _ = fgk_files(tmp_path)
    output = results / "shuffles.csv"
    output.write_text("existing results")
    result = fgk_run(tmp_path, 3, PERIOD="4")
    assert result.returncode != 0
    assert "42" in result.stderr and "period" in result.stderr.lower()
    assert output.read_text() == "existing results"


RED_DRIVER = """
import runpy, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
import paths, pipeline
with patch("concurrent.futures.ProcessPoolExecutor", ThreadPoolExecutor), patch.object(
    pipeline, "find", return_value=(np.array([[10., 2.]]), [])
):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""


def red_files(tmp_path):
    data = tmp_path / "data"
    out = data / "ruleout" / "out"
    out.mkdir(parents=True)
    pd.DataFrame({"tic": [42], "P": [2.0], "RADIUS": [0.4], "kind": ["nine"], "score": [10.0]}).to_parquet(
        data / "ruleout_signals.parquet"
    )
    pd.DataFrame({"tic": [42], "sector": [1]}).to_parquet(data / "todo.parquet")
    a = np.ones((1, 5, 144))
    np.savez(out / "ab_42.npz", A=a, B=a, F=a[:, :3], t0=np.array([1700.0]), sec=np.array([1]))
    return out


@pytest.mark.parametrize("count", [7, 0])
def test_red_dwarf_follows_the_requested_count(tmp_path, count):
    out = red_files(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", RED_DRIVER, str(SRC / "ruleout" / "shuffle.py"), str(count), "42"],
        cwd=tmp_path,
        env={**os.environ, "SEARCH": ""},
        text=True,
        capture_output=True,
        timeout=60,
    )
    path = out / "shuf_42_2.000.parquet"
    if count == 0:
        assert result.returncode != 0 and "positive" in result.stderr
        assert not path.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert pd.read_parquet(path).j.tolist() == list(range(count))


@pytest.mark.parametrize("mode", ["", "large"])
def test_only_complete_runs_support_a_vetting_decision(tmp_path, mode):
    """The decision reader needs 1,000 distinct trials and a finite observed score.

    Run it against both output formats in a separate process. The full verdict
    script also needs unrelated pixel measurements and telescope controls.
    Check a valid run, a short run, extra trials, duplicates and a missing score.
    """
    red_files(tmp_path)
    code = """
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,sys.argv[1])
import paths, verdicts
if paths.stars.LARGE:
    dest = Path('results/large')
    dest.mkdir(exist_ok=True)
    pd.DataFrame({
        'tic':[42,43,44,45], 'period_d':2., 'own_transits':'kept',
        'shuffles':[1000,999,1001,1000], 'as_strong':[3,0,1,0],
        'S':[10.,10.,10.,np.nan]
    }).to_csv(dest/'shuffles.csv',index=False)
    assert verdicts.shuffles().to_dict()=={'42_2.000':3}, verdicts.shuffles()
else:
    path = Path(paths.WORK) / 'out' / 'shuf_42_2.000.parquet'
    for ids,valid in [(range(1000), True), (range(999), False), (range(1001), False), ([0]*1000,False)]:
        pd.DataFrame({'tic':42,'j':ids,'S':10.,'P':2.}).to_parquet(path)
        got = verdicts.shuffles().to_dict()
        assert got == ({'42_2.000':1000} if valid else {}), got
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(SRC / "ruleout")],
        cwd=tmp_path,
        env={**os.environ, "SEARCH": mode},
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
