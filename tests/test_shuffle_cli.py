"""Check the FGK shuffle job with a deterministic period finder, without the full survey."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "large" / "shuffle.py"

# Drive the command's job selection, ordering, cached rows and CSV output. A fixed
# peak keeps the period finder and child processes out of this accounting check.
DRIVER = """
import runpy, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
import paths, fold2
with patch("concurrent.futures.ProcessPoolExecutor", ThreadPoolExecutor), patch.object(
    fold2, "find", return_value=(np.array([[10., 2.]]), [])
):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize("full_survey", [True, False])
def test_shuffle_uses_the_requested_count_even_with_a_longer_cache(tmp_path, full_survey):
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

    for count in (7, 3):
        result = subprocess.run(
            [sys.executable, "-c", DRIVER, str(SCRIPT), str(count), "1"],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        rows = pd.read_csv(results / "shuffles.csv")
        assert rows.own_transits.tolist() == ["kept", "removed"]
        assert rows.shuffles.tolist() == [count, count]
        assert rows.as_strong.tolist() == [count, count]
    assert len(pd.read_parquet(data / "shuffles" / "42_2.000_kept.parquet")) == 7
