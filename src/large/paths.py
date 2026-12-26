"""Where the scripts of the search around Sun-like stars read and write. Run them from the root of the repository."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(Path(__file__).parent), str(ROOT / "src")) if p not in sys.path]
DATA = "data/large/"  # downloads and intermediate results, not in git
RESULTS = "results/large/"  # the small tables behind the numbers of the paper
SEARCH = DATA + "search"  # light curves, network outputs and peaks of every shard
TABLES = DATA + "tables/"
STARS = (
    DATA + "stars.parquet"
)  # TESS header of every star: position, brightness, radius, temperature, gravity
LIGHT_CURVES = DATA + "light_curves.parquet"  # tic, sector and address of every 2-minute light curve
NETWORK = "data/models/large_{}.pt"  # 0 is trained on even TIC numbers and searches the odd ones
SIGNALS = RESULTS + "signals.csv"  # the seven signals and the other signals of their stars
for d in (TABLES, RESULTS):
    Path(d).mkdir(parents=True, exist_ok=True)
