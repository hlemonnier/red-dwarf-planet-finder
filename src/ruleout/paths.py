"""Where the scripts that try to rule signals out read and write. Run them from the root of the repository."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src")]

import fold, stars  # noqa: E402, they need the path above

SIGNALS = stars.FOLDER + "ruleout_signals.parquet"  # the new signals, the real planets and the impostors
READ = stars.TODO  # sectors that the search has read
WORK = stars.FOLDER + "ruleout/"  # downloads and intermediate results, about 25 GB, not in git
RESULTS = "results/ruleout_large/" if stars.LARGE else "results/ruleout/"
NEW = "seven" if stars.LARGE else "nine"  # the kind of the signals that are not controls
CHECKED = [NEW, "listed"] if stars.LARGE else [NEW]  # with the public signals of the same stars
if stars.LARGE:
    fold.DUR, fold.STEP = stars.DURATIONS, stars.STEPS
for d in ("tpf", "cut", "gaia", "prf", "dss", "odds", "out"):
    Path(WORK + d).mkdir(parents=True, exist_ok=True)
Path(RESULTS).mkdir(parents=True, exist_ok=True)


def name(tic, period):
    """one star can have two signals"""
    return f"{tic}_{period:.3f}"
