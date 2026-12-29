# Finding planets in raw TESS light curves

[![Checks](https://github.com/hlemonnier/red-dwarf-planet-finder/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/hlemonnier/red-dwarf-planet-finder/actions/workflows/tests.yml) · [MIT license](LICENSE)

A neural network searches TESS brightness measurements for the repeating dips of a transit. It reads the raw light curve alongside three detrended versions to distinguish a short dip from spots and flares.

**Seven signals remain candidates. None is a confirmed planet.** The search covered 57,276 red dwarfs and 278,071 hotter stars of spectral types F, G and K. The [draft paper](paper/paper.pdf) reports both searches.

[Red dwarf checks](results/ruleout/verdicts.csv) · [FGK checks](results/ruleout_large/verdicts.csv) · [Test plan](docs/plan.md) · [Search a star](#try-it-on-a-star)

## How many injected planets did the methods find?

Each trial inserts one simulated planet in a real light curve. At a 5% false alarm rate, the recovery rates on previously unseen stars were as follows.

| Test sample | Neural network | Gaussian process |
| --- | ---: | ---: |
| 3,000 red dwarfs | 46.8% | 41.0% |
| 296 FGK stars | 58.1% | 51.4% |

The running median recovered 32.7% in the red dwarf test. The Gaussian process follows [nuance](https://arxiv.org/abs/2402.06835). The second network received additional training on hotter stars. Compare methods within each sample. The recovery rates measure injected signals and cannot give the chance that an individual candidate is real.

![Fraction of injected planets recovered by planet radius for the three methods](docs/recovery.png)

## Recheck the scores offline

Use Python 3.13. The repository includes trained models and test tables. After installation, these commands need neither a GPU nor a cloud account.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/score.py data/final_net.parquet data/final_classic.parquet
python -m pytest -q
```

In the scoring command’s output, compare the `control cleaned FAR 5%` row with the red dwarf results above. The tests also recompute the [FGK recovery rates](results/large/injection_tests.csv) and check the published candidate verdicts.

## From sixteen signals to seven candidates

The follow-up examined sixteen signals absent from the official lists used in the study. Thirteen checks with written limits left two candidates around red dwarfs and five around hotter stars that nobody else presents as candidates, as far as the sources read show. Four of the seven had been detected by other searches, which did not keep them. The notes below name them. Two other signals passed but need more observations. Four failed. The remaining three had prior reports, and all three passed.

**The odds were corrected on 28 December 2026.** Version 1.1.0 of TRICERATOPS, the package behind check 11, rates neighbour stars too low, so the odds published here before were too optimistic. With the error corrected, none of the seven candidates would pass the limit of check 11 as it was first written, which counts every neighbour. The check now leaves out the neighbours that the images exclude. This rule was changed after the results of most signals were known. It removes TIC 220473814 from the candidates and adds TIC 610481. The end of [`docs/vetting_plan.md`](docs/vetting_plan.md) has the details.

![The nine signals of the red dwarfs, folded at their period](results/ruleout/transits.png)

![The signals of the FGK stars, folded at their period](results/ruleout_large/transits.png)

*Grey: data that the search read. Blue: data that it never read. The period and date of each curve come from both.*

## Trying to rule out sixteen signals

The checks and their limits are in [`docs/vetting_plan.md`](docs/vetting_plan.md). Every number behind a verdict is in [`results/ruleout/verdicts.csv`](results/ruleout/verdicts.csv) for the red dwarfs and [`results/ruleout_large/verdicts.csv`](results/ruleout_large/verdicts.csv) for the FGK stars.

**Red dwarfs**

| Star | Period (days) | Earth radii | Shuffles that do as well, of 1,000 | Chance of a false positive | With Gaia DR4 | With every neighbour | Verdict | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TIC 155565608 | 3.904 | 1.5 | 0 | 34% | 6.7% | 61% | survivor | Something pulls on the star, see below. Detected in October 2026 by [eumemic](https://github.com/eumemic/exoplanets), who set it aside because of a neighbour. The pixels exclude the most likely one by 5σ |
| TIC 34518642 | 1.168 | 1.3 | 0 | 3.9% | 2.2% | 95% | survivor | Faint star, no speed measurement possible. Detected in October 2026 by eumemic; it failed one of their automatic tests |
| TIC 27305542 | 2.142 | 1.2 | 0 | 5.6% | 2.3% | 31% | unproven | No unseen data yet |
| TIC 96202086 | 15.795 | 1.1 | 1 | 6.4% | 8.7% | 24% | unproven | One unseen transit, too few to tell |
| TIC 220473814 | 4.879 | 1.1 | 0 | 38% | 35% | 71% | rejected | A star 9 arcseconds away is not excluded and makes the dip with a chance of 29%, above the limit of 10%. A survivor before the correction. Two other searches had met the signal without keeping it |
| TIC 92350382 | 12.881 | 1.7 | 208 | 2.6% | 0.4% | 18% | rejected | A second dip, and 208 of 1,000 shuffles do as well |
| TIC 257433294 | 5.345 | 1.7 | 0 | 3.9% | 1.3% | 35% | survivor | Posted in October 2026 by [eumemic](https://github.com/eumemic/exoplanets) and [ahrazzle](https://github.com/ahrazzle/exoplanets) |
| TIC 239585318 | 1.984 | 1.5 | 0 | 7.5% | 3.7% | 97% | survivor | Posted by eumemic and ahrazzle, and by [AClaybrook](https://github.com/AClaybrook). Rejected before the rule of check 11 changed |
| TIC 257484286 | 6.196 | 2.2 | 10 | 2.6% | 0.5% | 3.5% | survivor | Posted by eumemic and ahrazzle; 10 of 1,000 shuffles do as well, exactly at the limit |

**FGK stars** (the last two were posted by others and are here for comparison)

| Star | Period (days) | Earth radii | Shuffles that do as well, of 1,000 | Chance of a false positive | With Gaia DR4 | With every neighbour | Verdict | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TIC 408248459 | 9.539 | 2.3 | 0 | 2.6% | 0.5% | 43% | survivor | A raw peak in the output of [jyoush](https://github.com/jyoush/TESS_Transit_Search). Another candidate of this star is known at 3.29 days |
| TIC 806647328 | 5.891 | 2.2 | 0 | 9.7% | 1.6% | 95% | survivor | Twin stars; which one is unknown. A raw peak in the output of [desenyon](https://github.com/desenyon/PlanetFinder) |
| TIC 263971927 | 4.340 | 1.5 | 0 | 7.8% | 0.9% | 85% | survivor | Found on no list |
| TIC 178807399 | 5.985 | 1.7 | 0 | 5.0% | 34% | 80% | survivor | Found on no list. The star is double: the planet has 1.7 Earth radii around the brighter star (66%) or about 3 around the fainter one (34%) |
| TIC 610481 | 7.767 | 2.5 | 0 | 3.7% | 0.4% | 62% | survivor | Found on no list. Rejected before the rule of check 11 changed: a star 22.5 arcseconds away could make the dip, but the pixels exclude it by 14 sigma |
| TIC 806647328 | 2.337 | 1.5 | 17 | 80% | 82% | 96% | rejected | Its transits differ in depth more than chance allows, 17 of 1,000 shuffles do as well, above the limit of 10, and a neighbour may make the dip |
| TIC 233711812 | 2.928 | 0.8 | 15 | 20% | 20% | 83% | rejected | 15 of 1,000 shuffles do as well, above the limit of 10, and the chance that a neighbour makes the dip is 16%. Found on no list |
| TIC 806647328 | 2.861 | 2.2 | not run | 2.0% | 0.4% | 86% | survivor | Posted before by NASA's search and [ExoMiner++](https://zenodo.org/records/17707413) |
| TIC 806647328 | 6.827 | 2.5 | not run | 1.5% | 0.3% | 72% | survivor | Posted before by the same two |

- **Survivor:** passes the checks and is seen again in data that the search never read. **Unproven:** passes, but there is no such data, or too little. **Rejected:** fails a check.
- **The same checks were run on controls.** They reject 23 of 24 known false positives; the one that passes is NGTS J0930-18, a star as small as a giant planet. They also reject real planets by mistake: 2 of 24 around red dwarfs, and 8 of 24 around FGK stars. With check 11 as first written and the corrected odds, it would be 12 and 14. So an FGK signal that is rejected is not proven, rather than proven false.
- **The chance of a false positive** comes from [TRICERATOPS](https://github.com/stevengiacalone/triceratops), with three of its errors corrected. It assumes that the dip is real, which is why it is low even for TIC 92350382, which is rejected. The first value leaves out the neighbours that the pixels exclude, and check 11 uses it. "With Gaia DR4" adds what Gaia says about companion stars. "With every neighbour" is the value that the first rule of check 11 used, for the same limit of 50%, and of 10% for a neighbour.
- **The checks of the FGK stars are not blind.** The limits are the same, word for word, but earlier results of these signals were known, and all of them had been kept because they come back in data that the search never read ([`docs/vetting_plan_large.md`](docs/vetting_plan_large.md)).
- **What a survivor still needs:** a spectrum and a sharp image, from a telescope on the ground. No light curve can replace them.

## Something pulls on the star of the best signal

![The curved path of TIC 155565608 and what can cause it](results/ruleout/pull.png)

*Left and centre: how far the star strays from a straight path. Right: planets that explain it, darker is more probable.*

Gaia's data release of December 2026 lists TIC 155565608 among the stars whose path is curved, so something unseen pulls on it. If that is a small star, the planet could belong to it and be larger than it seems. `src/ruleout/hidden.py` compares every possible companion with Gaia's single positions, speeds and sharp image of the star.

- **What pulls is most likely a second, giant planet** of 0.5 to 3.5 Jupiter masses. It is a candidate too: Gaia watched for 5 years, less than its likely orbit.
- **Gaia excludes 93% of the companion stars that could have been there.** With that, the chance that the signal is not a planet of this star falls from 34% to 7%.
- **The fit was tested on the controls.** Among 43 stars it finds a curved path for two, the same two as Gaia.
- This part was written after the checks, so no verdict depends on it.

Read the [draft paper](paper/paper.pdf). ExoFOP, the site where astronomers follow up candidates, has only accepted candidates published in a peer-reviewed journal since August 2026. The upload file is ready in [`paper/exofop/`](paper/exofop), and nothing has been sent.

## Try it on a star

```bash
python src/search_star.py 417732194 --plot transit.png
```

This downloads the star's light curves from NASA's public bucket, runs the three methods and prints the best periods. All three methods recover a period near 5.30742 days in this example. Small differences in fitted depths can occur across runs. The star must be one of the 57,276 red dwarfs (`data/targets.parquet`).

```
method  rank  score  period_d  transit_btjd  hours  depth_ppm  transits
   net     1   12.3   5.30742      1818.986    0.7     3837.0        13
   med     1   10.5   5.30742      1818.990    0.7     2815.0        13
    gp     1   10.9   5.30742      1818.990    0.7     2876.0        13
```

For Sun-like stars, use the [FGK guide](src/large/README.md). To inspect a dip from either sample independently, `simple_look.py` takes NASA's light curves, removes a running median and stacks the predicted transits:

```bash
python src/simple_look.py 155565608 3.903728 3346.9483 look.png
```

The dip shows for the seven survivors and for TIC 220473814, some more clearly than others:

| Star | Period and date to type | Dip (ppm) | Scatter (ppm) |
| --- | --- | --- | --- |
| TIC 155565608 | `3.903728 3346.9483` | 272 | 47 |
| TIC 34518642 | `1.168172 3201.3043` | 2,339 | 273 |
| TIC 220473814 | `4.879211 2602.4285` | 285 | 61 |
| TIC 806647328 | `5.89092 2674.735` | 1,281 | 279 |
| TIC 178807399 | `5.985249 3307.219` | 485 | 140 |
| TIC 263971927 | `4.340432 2708.991` | 370 | 124 |
| TIC 408248459 | `9.539228 3321.728` | 506 | 257 |
| TIC 610481 | `7.767152 3501.900` | 1,117 | 307 |

## What the numbers do not show

The first point is about both searches, the others about the red dwarfs.

- **On the FGK stars the lead at a 1% false alarm rate rests on few stars.** That rate was the main number of the plan ([`docs/plan_large.md`](docs/plan_large.md)). On 296 stars the network finds 42.2% against 33.4% for the Gaussian process, with three control stars above the threshold. On the most variable stars the network does not beat it.
- **At a 1% false alarm rate the lead is not proven:** 32.4% against 30.8% for the Gaussian process, 95% interval of the difference −0.9 to +6.1 points. If stars with known signals stay in the control sample, the Gaussian process is slightly ahead, also within chance.
- **On the 272 known candidates of the sample the two tie:** each finds 257, the running median 234, each above its own threshold at 5% false alarms.
- **The main number changed once.** The plan first compared the methods at 1%. It moved to 5% after the 400-star pilot and before the final test ([`docs/plan.md`](docs/plan.md)).
- **The threshold of the blind search was lowered after the test,** from 11.6 to 7.1, by leaving out control stars where NASA reports the same signal. The nine signals above score between 7.3 and 8.4, so none passes the planned threshold.
- **The search is incomplete above 10 days.** Its trial periods are too far apart there, an error found after the search. With closer periods on 500 of the test stars (`fine_grid.py`), the network finds 31.2% of the planets above 10 days instead of 27.5%. Over all periods it finds 46.0% instead of 45.4%, and its lead over the Gaussian process is 6.8 points instead of 5.6. The 57,276 stars were not searched again.
- **Half of sectors 97 and 98 was not searched.** They last about twice as long as the others, and `src/lc.py` keeps the first 29.2 days. This touches 2,183 of the 178,750 light curves, on 2,016 stars. It was found after the search.
- **The vetting rules were tuned on 255 official candidates,** of which they keep 233. Twenty signals were rejected by eye, without a second reader.
- **"A candidate in no source checked" is not "new".** Two of the survivors around red dwarfs turned out on 29 December 2026 to have been detected before. Papers, ExoFOP, Zenodo and the public code of about fifteen other searches were read. Most of the table of [NEMESIS II](https://arxiv.org/abs/2611.21758) is not public yet.
- **Three checks of the plan were measured but reject nothing at this stage:** the position of the star during the transit, the sky background, and dates shared by several stars. The nine signals above went through the first two later, and none of them shares its dates with another star.
- **One method of the checks was replaced after first results.** The first photometry of the unseen data lost known planets. The new one was judged on those planets, and the limits did not move. For six of the nine signals, some of the unseen data had already served to select them.
- **Planets were injected after NASA's own processing,** so what that processing removes is not counted.

## Checks before that, on all signals

| Check | Script | Outcome |
| --- | --- | --- |
| Number of transits, depth, duration, odd and even transits, second dip, depth by sector, spots, seen by a classical method | `vet_all.py`, `select_c.py` | 533 of 1,818 signals pass |
| Which star makes the dip, from the pixels | `pix_all.py` | 350 of 533 |
| Same search on light curves cut in half-day blocks and shuffled | `modal_search.py --scr`, `scramble.py` | On stars where NASA found nothing: 69 signals pass, against 8 in the shuffled data. On all stars: 533 against 154 |
| Predicted dates, in full-frame data the search never read | `confirm.py` | all 18 known candidates deep enough to test are seen again |
| Size, date and orbit | `fit.py`, `ephemeris.py` | 42 signals fitted |
| Official lists | `catalog.py` | 18 of the 42 listed, 2 belong to a listed neighbour |

## What is in the repository

- `src/`: the network (`net.py`), the two classical methods (`gp.py`, `classic.py`), the period search (`fold.py`, `pipeline.py`) and the checks. `modal_*.py` build the data, train and search on [Modal](https://modal.com).
- `src/large/`: the search of the 278,071 FGK stars, with its own [README](src/large/README.md). `results/large/`: the tables behind its numbers. [`reported_by.csv`](results/large/reported_by.csv) names who else reported each signal, with a link.
- `data/models/`: the two networks of each search. Each star is searched by the one trained on the other half of the sample.
- `data/*.parquet`: the star list, the raw output of the final test, NASA's own signals and the table of each check. `results/`: the candidate table.
- `src/ruleout/`: the thirteen checks in the order of the plan, and the search for hidden companions. `results/ruleout/` and `results/ruleout_large/`: their results for the red dwarfs and for the FGK stars.
- `docs/`: the plans written before the final test and before the checks, the log of the test, and the search code as it was frozen (`docs/frozen`).
- `paper/`: the draft paper and the ExoFOP file, built from `results/`. `arxiv.sh` collects the sources for arXiv.

`pytest` recomputes results from the tables, checks hashes for the archived implementation and finds a simulated planet with each method.

## Rebuilding everything

Run the scripts from the repository root in a separate checkout. The workflow below downloads the light curves and uses paid Modal compute to train, evaluate and search. It can replace the published tables. The score check above is sufficient to inspect the saved test.

### Prepare the red dwarf sample

List the light curves, read their headers in four partitions and build the sample tables.

```bash
python src/list_lc.py
for i in 0 1 2 3; do python src/headers.py $i 4; done
python src/sample.py
```

### Build the data and train on Modal

The original build used 178,750 light curves. The packed halves of the star sample total about 12 GB.

```bash
modal run src/modal_build.py
modal run src/modal_pack.py
```

Train both folds using the published settings.

```bash
modal run src/modal_train.py --minutes 60 --tag final --folds 0,1 --over '{"K": 16, "lr": 0.002}'
```

### Score both halves and search

The fine-grid comparison runs the test with closer periods. The original run took about 45 minutes on four cores.

```bash
modal run src/modal_eval.py --n 1500 --folds 0,1 --tag final --seed 2 --methods net --out data/final_net.parquet
modal run src/modal_eval.py --n 1500 --folds 0,1 --tag final --seed 2 --methods med,gp --out data/final_classic.parquet
python src/score.py data/final_net.parquet data/final_classic.parquet
python src/fine_grid.py run 500 && python src/fine_grid.py score
modal run src/modal_search.py
```

This is the search of the red dwarfs; the steps of the other one are in [`src/large/README.md`](src/large/README.md). The checks run on an ordinary computer: `src/ruleout/run_all.sh` goes from the downloads (about 25 GB) to the tables of the paper. With `SEARCH=large` in front, it does the same for the signals of the FGK stars.

The original red dwarf project reported a Modal cost of 9.05 USD. This historical figure is not a budget for rerunning both searches. The checks need the light curves in `data/pack`. The official lists (`data/cat`) are not included: `catalog.py` says which ones it reads. A few joins between the tables of the checks were made by hand and have no script. `modal_eval.py`, which launches the final test, was edited just before the test started, after its checksum was taken, so it is not among the frozen files.

## Contributing

Run `ruff format --check .`, `ruff check .` and `python -m pytest -q`. For search changes, include a small injected-transit example and keep the frozen implementation and published test tables intact. For a candidate follow-up, provide the TIC number, sectors, time system and a link to the observations.

[Cite the code](CITATION.cff) with the revision and the sample used.

## Licence

The acknowledgments of the paper say how generative AI was used. The code is under the [MIT licence](LICENSE); the paper, figures and tables are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The light curves, pixels and catalogues belong to the TESS, Kepler, Gaia and ZTF archives.
