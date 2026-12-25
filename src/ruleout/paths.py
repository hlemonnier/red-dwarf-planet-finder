"""Where the scripts that try to rule signals out read and write. Run them from the root of the repository."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src")]
SIGNALS = "data/ruleout_signals.parquet"  # the nine signals, the 24 real planets and the 12 impostors
READ = "data/todo.parquet"  # sectors that the search has read
WORK = "data/ruleout/"  # downloads and intermediate results, about 25 GB, not in git
RESULTS = "results/ruleout/"
for d in ("tpf", "cut", "gaia", "prf", "dss", "odds", "out"):
    Path(WORK + d).mkdir(parents=True, exist_ok=True)
Path(RESULTS).mkdir(parents=True, exist_ok=True)


def name(tic, period):
    """one star can have two signals"""
    return f"{tic}_{period:.3f}"
