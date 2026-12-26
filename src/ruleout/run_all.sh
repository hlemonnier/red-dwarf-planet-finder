#!/bin/bash
# The thirteen checks from nothing, on the new signals and the controls. Run from the root of the repository.
# With SEARCH=large in the environment, the signals are those of the FGK stars instead of the red dwarfs.
# Downloads about 25 GB in data/ruleout/. The shuffles and the odds take a few hours on four CPU cores.
# TRICERATOPS 1.1.0 needs pandas 2: give the Python of an environment that has both in TRICERATOPS_PYTHON.
set -e
c=src/ruleout
python $c/network.py
python $c/fetch.py
new=$(python -c "import sys; sys.path.insert(0, '$c'); import paths; print(*paths.CHECKED)")
for k in $new planet impostor; do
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
signals="import sys; sys.path.insert(0, '$c'); import paths, pandas as pd; s = pd.read_parquet(paths.SIGNALS)"
stars=$(python -c "$signals; print(*s.tic[s.kind.isin(paths.CHECKED)].unique(), sep=',')")
all=$(python -c "$signals; print(*s.tic.unique())")
python $c/shuffle.py 1000 "$stars"
python $c/odds.py prepare "${new// /,},planet,impostor"
for t in $all; do "${TRICERATOPS_PYTHON:-python}" $c/odds.py run "$t" 100000 5; done
python $c/refit.py
python $c/date_test.py known
OMP_NUM_THREADS=1 python $c/date_test.py simulated
python $c/archives.py
python $c/completeness.py
"${TRICERATOPS_PYTHON:-python}" $c/hidden.py
for t in ${stars//,/ }; do "${TRICERATOPS_PYTHON:-python}" $c/odds.py gaia "$t" 100000 5; done
if [ "$SEARCH" = large ]; then
  "${TRICERATOPS_PYTHON:-python}" $c/odds.py pair 178807399 100000 5
else
  "${TRICERATOPS_PYTHON:-python}" $c/pull.py 155565608
fi
python $c/verdicts.py
python $c/exofop.py
python $c/folded.py
python paper/tables.py
