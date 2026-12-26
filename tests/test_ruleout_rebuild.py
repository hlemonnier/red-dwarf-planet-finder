"""Rebuild an FGK star from a TESS-shaped file without a pre-existing evidence cache."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "src" / "ruleout" / "network.py"


def test_long_sector_rebuild_uses_the_fgk_model_and_keeps_both_clocks(tmp_path):
    data = tmp_path / "data" / "large"
    data.mkdir(parents=True)
    (tmp_path / "data" / "models").symlink_to(ROOT / "data" / "models", target_is_directory=True)
    pd.DataFrame({"tic": [42, 42]}).to_parquet(data / "ruleout_signals.parquet")
    pd.DataFrame({"tic": [42], "sector": [97], "key": ["example.fits"]}).to_parquet(data / "todo.parquet")
    n = 26_000
    ticks = np.arange(n)
    rng = np.random.default_rng(42)
    columns = [
        fits.Column(name="TIME", format="D", array=2000 + ticks / 720),
        fits.Column(name="CADENCENO", format="J", array=ticks + 100_000),
        fits.Column(name="QUALITY", format="J", array=np.zeros(n)),
        fits.Column(name="PDCSAP_FLUX", format="E", array=rng.normal(1000, 0.1, n)),
    ]
    for name in ["SAP_BKG", "MOM_CENTR1", "MOM_CENTR2", "POS_CORR1", "POS_CORR2"]:
        columns.append(fits.Column(name=name, format="E", array=rng.normal(size=n)))
    header = fits.PrimaryHDU()
    header.header["CAMERA"] = 1
    header.header["CCD"] = 2
    table = fits.BinTableHDU.from_columns(columns)
    fits.HDUList([header, table]).writeto(tmp_path / "example.fits")

    runner = """
import runpy, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]).parent))
with patch("requests.get") as fetch:
    fetch.return_value.content = Path("example.fits").read_bytes()
    runpy.run_path(sys.argv[1], run_name="__main__")
    fetch.assert_called_once()
"""
    result = subprocess.run(
        [sys.executable, "-c", runner, str(NETWORK)],
        env={**os.environ, "SEARCH": "large", "OMP_NUM_THREADS": "1"},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    with np.load(data / "ruleout" / "out" / "ab_42.npz") as z:
        assert z["sec"].tolist() == [97, 97]
        assert z["A"].shape == z["B"].shape == (2, 9, 4200)
        assert np.isfinite(z["A"]).all() and (z["B"][:, -1] > 0).any()
        assert z["F"].shape == (2, 3, 4200)
        assert z["X"].shape == (2, 5, 4200)
        np.testing.assert_allclose(z["clock"][:, 0], z["t0"])
        np.testing.assert_allclose(z["t0"][1] - z["t0"][0], 4200 / 144, atol=1e-6)

    # Feed the exact same public data format to the survey's own single-star CLI.
    # The follow-up must recover the evidence used to rank the peaks, including
    # the rounding applied when the survey writes its intermediate files.
    (data / "todo.parquet").rename(data / "light_curves.parquet")
    (tmp_path / "signals.csv").write_text("tic\n42\n")
    survey = """
import runpy, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]).parent))
sys.argv = [sys.argv[1], "signals.csv", "survey"]
with patch("http.client.HTTPSConnection") as client:
    raw = Path("example.fits").read_bytes()
    response = client.return_value.getresponse.return_value
    response.status = 200
    response.headers = {"Content-Length": str(len(raw))}
    response.read.return_value = raw
    runpy.run_path(sys.argv[0], run_name="__main__")
"""
    comparison = subprocess.run(
        [sys.executable, "-c", survey, str(ROOT / "src" / "large" / "star_data.py")],
        env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert comparison.returncode == 0, comparison.stderr
    with (
        np.load(tmp_path / "survey" / "star" / "42.npz") as reference,
        np.load(data / "ruleout" / "out" / "ab_42.npz") as actual,
    ):
        for key in ("sec", "t0", "A", "B"):
            np.testing.assert_array_equal(actual[key], reference[key.lower()], err_msg=key)
