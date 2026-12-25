#!/bin/bash
# The thirteen checks from nothing, on the nine signals and the controls. Run from the root of the repository.
# Downloads about 25 GB in data/ruleout/. The shuffles and the odds take a few hours on four CPU cores.
# TRICERATOPS 1.1.0 needs pandas 2: give the Python of an environment that has both in TRICERATOPS_PYTHON.
set -e
c=src/ruleout
python $c/network.py
python $c/fetch.py
for k in nine planet impostor; do
  python $c/starpix.py $k
  python $c/photometry.py $k
  python $c/timing.py $k
  python $c/unseen.py $k
  python $c/which_star.py $k
done
python $c/mixes.py
python $c/single_transits.py
python $c/second_dip.py
python $c/plates.py
python $c/background.py
nine=$(python -c "import pandas as pd; s = pd.read_parquet('data/ruleout_signals.parquet'); print(*s.tic[s.kind == 'nine'], sep=',')")
all=$(python -c "import pandas as pd; print(*pd.read_parquet('data/ruleout_signals.parquet').tic.unique())")
python $c/shuffle.py 1000 "$nine"
python $c/odds.py prepare nine,planet,impostor
for t in $all; do "${TRICERATOPS_PYTHON:-python}" $c/odds.py run "$t" 100000 5; done
python $c/refit.py
python $c/date_test.py known
OMP_NUM_THREADS=1 python $c/date_test.py simulated
python $c/archives.py
python $c/completeness.py
"${TRICERATOPS_PYTHON:-python}" $c/hidden.py
for t in ${nine//,/ }; do "${TRICERATOPS_PYTHON:-python}" $c/odds.py gaia "$t" 100000 5; done
"${TRICERATOPS_PYTHON:-python}" $c/pull.py 155565608
python $c/verdicts.py
python $c/exofop.py
python $c/folded.py
python paper/tables.py
