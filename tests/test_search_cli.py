"""Check the single-star entry point without contacting NASA."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SEARCH = Path(__file__).resolve().parents[1] / "src" / "search_star.py"


@pytest.mark.parametrize("methods", ["net,unknown", "med,,gp", ""])
def test_bad_methods_fail_before_reading_any_data(tmp_path, methods):
    result = subprocess.run(
        [sys.executable, str(SEARCH), "417732194", "--methods", methods],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--methods" in result.stderr and "net,med,gp" in result.stderr
    assert "Traceback" not in result.stderr


def test_star_without_usable_observations_explains_why(tmp_path):
    (tmp_path / "data").mkdir()
    pd.DataFrame({"tic": [42], "sector": [1], "key": ["mock.fits"]}).to_parquet(
        tmp_path / "data" / "todo.parquet"
    )
    # Substitute a rejected sector at the download boundary, keep the real CLI and filtering.
    runner = """
import runpy, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]).parent))
sys.argv = sys.argv[1:]
with patch("requests.get"), patch("lc.grid", return_value=None):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-c", runner, str(SEARCH), "42"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "TIC 42" in result.stderr and "no usable" in result.stderr.lower()
    assert "Traceback" not in result.stderr


def test_red_dwarf_command_cannot_run_the_wrong_model_for_fgk(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SEARCH), "806647328"],
        env={**os.environ, "SEARCH": "large"},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "src/large/README.md" in result.stderr and "SEARCH" in result.stderr
    assert "Traceback" not in result.stderr
