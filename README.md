# Finding planets around red dwarfs in raw TESS light curves

Red dwarfs are the stars around which TESS can see Earth-sized planets, but their spots and flares hide the transits. Classical searches flatten the star first, then look for dips that repeat. Here a neural network reads the light curve as it was recorded, and says for every moment how deep a transit could be there and how sure it is. These answers are log-likelihoods, so they add up over years of data and the search for a period stays the classical one.

**Result.** On 3,000 stars that no method had seen, each with one simulated planet, the network finds 46.8% of the planets at a 5% false alarm rate. A Gaussian process in the manner of [nuance](https://arxiv.org/abs/2402.06835) finds 41.0%, and a running median 32.7%.

![Planets found, by radius](docs/recovery.png)

The network then searched 57,276 red dwarfs. It leaves 22 strong signals that are on no official list. Others had already reported 11 of them, 2 are in the results of NASA's own search, and 9 were in no source checked by 25 December 2026. **None is a confirmed planet.** All 22 are in [`results/candidates_22.csv`](results/candidates_22.csv).

![The nine signals found in no source checked](docs/candidates.png)

## Try it on a star

```bash
pip install -r requirements.txt
python src/search_star.py 417732194 --plot transit.png
```

This downloads the star's light curves from NASA's public bucket, runs the three methods and prints the best periods. It takes about 20 seconds on four CPU cores and gives the same scores as the full search. The star must be one of the 57,276 of the sample (`data/targets.parquet`).

```
method  rank  score  period_d  transit_btjd  hours  depth_ppm  transits
   net     1   12.3   5.30742      1818.986    0.7     3837.0        13
   med     1   10.5   5.30742      1818.990    0.7     2815.0        13
    gp     1   10.9   5.30742      1818.990    0.7     2878.0        13
```

## What the numbers do not show

- **At a 1% false alarm rate the lead is not proven:** 32.4% against 30.8% for the Gaussian process, 95% interval of the difference −0.9 to +6.1 points. If stars with known signals stay in the control sample, the Gaussian process is slightly ahead, also within chance.
- **On the 272 known candidates of the sample the two tie:** each finds 257, the running median 243.
- **The main number changed once.** The plan first compared the methods at 1%. It moved to 5% after the 400-star pilot and before the final test ([`docs/plan.md`](docs/plan.md)).
- **The threshold of the blind search was lowered after the test,** from 11.6 to 7.1, by leaving out control stars where NASA reports the same signal. The nine unreported candidates score between 7.3 and 8.4, so none passes the planned threshold.
- **The vetting rules were tuned on 255 official candidates,** of which they keep 233. Twenty signals were rejected by eye, without a second reader.
- **"In no source checked" is not "new".** The candidate table of [arXiv 2612.26493](https://arxiv.org/abs/2612.26493), most of the table of [NEMESIS II](https://arxiv.org/abs/2611.21758) and several public lists on GitHub were not read.
- **Planets were injected after NASA's own processing,** so what that processing removes is not counted.

## Checks on the signals

| Check | Script | Outcome |
| --- | --- | --- |
| Odd and even transits, second dip, depth by sector, spots, shared dates | `vet_all.py`, `select_c.py` | 533 of 1,818 signals pass |
| Which star makes the dip, from the pixels | `pix_all.py` | 350 of 533 |
| Same search on light curves cut in half-day blocks and shuffled | `scramble.py` | 69 real stars pass the rules, 8 shuffled ones |
| Predicted dates, in full-frame data the search never read | `confirm.py` | all 18 known candidates deep enough to test are seen again |
| Size and orbit | `fit.py` | 42 signals fitted |
| Official lists | `catalog.py` | 18 of the 42 listed, 2 belong to a listed neighbour |

## What is in the repository

- `src/`: the network (`net.py`), the two classical methods (`gp.py`, `classic.py`), the period search (`fold.py`, `pipeline.py`) and the checks. `modal_*.py` build the data, train and search on [Modal](https://modal.com).
- `data/models/`: the two trained networks. Each star is searched by the one trained on the other half of the sample.
- `data/*.parquet`: the star list, the raw output of the final test, NASA's own signals and the table of each check. `results/`: the candidate table.
- `docs/`: the plan written before the final test, its log, and the search code as it was frozen (`docs/frozen`).

`pytest` recomputes the published numbers from the tables, checks that the search code is still the frozen one, and finds a simulated planet with each method.

## Rebuilding everything

Scripts run from the root of the repository.

```bash
modal run src/modal_build.py      # 178,750 light curves
modal run src/modal_pack.py       # two halves of the stars, 12 GB in all
modal run src/modal_train.py --minutes 60 --tag final --folds 0,1 --over '{"K": 16, "lr": 0.002}'
modal run src/modal_eval.py --n 1500 --folds 0,1 --tag final --seed 2 --methods net --out data/final_net.parquet
modal run src/modal_eval.py --n 1500 --folds 0,1 --tag final --seed 2 --methods med,gp --out data/final_classic.parquet
python src/score.py data/final_net.parquet data/final_classic.parquet
modal run src/modal_search.py     # then the checks above
```

The whole project cost 9.05 USD on Modal. The checks need the light curves in `data/pack`. The official lists (`data/cat`) are not included: `catalog.py` says which ones it reads. A few joins between the tables of the checks were made by hand and have no script. `modal_eval.py`, which launches the final test, was edited just before the test started, after its checksum was taken, so it is not among the frozen files.
