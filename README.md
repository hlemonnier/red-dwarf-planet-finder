# Finding planets around red dwarfs in raw TESS light curves

Red dwarfs are the stars around which TESS can see Earth-sized planets, but their spots and flares hide the transits. Classical searches flatten the star first, then look for dips that repeat. Here a neural network reads the light curve with its spots and flares in place, next to three copies with the slow changes removed, and says for every moment how deep a transit could be there and how sure it is. These answers are log-likelihoods, so they add up over years of data and the search for a period stays the classical one.

**Result.** On 3,000 stars that no method had seen, each with one simulated planet, the network finds 46.8% of the planets at a 5% false alarm rate. A Gaussian process in the manner of [nuance](https://arxiv.org/abs/2402.06835) finds 41.0%, and a running median 32.7%.

![Planets found, by radius](docs/recovery.png)

The network then searched 57,276 red dwarfs. It leaves 22 strong signals that are on no official list. Others had already reported 11 of them and 2 are in the results of NASA's own search. The other 9 went through thirteen checks meant to rule them out, with limits written before each check was run. Three of them are left as candidates that nobody had posted: TIC 155565608, TIC 34518642 and TIC 220473814. Two more pass but wait for new data, and one is rejected. Other people had already posted the last three, of which two pass and one is rejected. **None is a confirmed planet.** All 22 are in [`results/candidates_22.csv`](results/candidates_22.csv).

![The nine signals, folded at their period](results/ruleout/transits.png)

*Grey: data that the search read. Blue: data that it never read. The period and date of each curve come from both.*

## Trying to rule out the nine signals

The checks and their limits are in [`docs/vetting_plan.md`](docs/vetting_plan.md). Every number behind a verdict is in [`results/ruleout/verdicts.csv`](results/ruleout/verdicts.csv).

| Star | Period (days) | Earth radii | Shuffles that do as well, of 1,000 | Chance of a false positive | With Gaia DR4 | Verdict | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TIC 155565608 | 3.904 | 1.5 | 0 | 34% | 4.1% | survivor | Something pulls on the star, see below |
| TIC 34518642 | 1.168 | 1.3 | 0 | 11% | 2.0% | survivor | Faint star, no speed measurement possible |
| TIC 220473814 | 4.879 | 1.1 | 0 | 18% | 2.0% | survivor | A faint star 9 arcseconds away is not excluded |
| TIC 27305542 | 2.142 | 1.2 | 0 | 10% | 1.9% | unproven | No unseen data yet |
| TIC 96202086 | 15.795 | 1.1 | 1 | 6% | 6.0% | unproven | One unseen transit, too few to tell |
| TIC 92350382 | 12.881 | 1.7 | 208 | 4% | 0.4% | rejected | A second dip, and 208 of 1,000 shuffles do as well |
| TIC 257433294 | 5.345 | 1.7 | 0 | 7% | 1.3% | survivor | Posted in October 2026 by [eumemic](https://github.com/eumemic/exoplanets) and [ahrazzle](https://github.com/ahrazzle/exoplanets) |
| TIC 239585318 | 1.984 | 1.5 | 0 | 24% | 2.1% | rejected | The chance that a neighbour makes the dip is 16%, above the limit of 10%. Posted by eumemic and ahrazzle, and by [AClaybrook](https://github.com/AClaybrook) |
| TIC 257484286 | 6.196 | 2.2 | 10 | 4% | 0.5% | survivor | Posted by eumemic and ahrazzle; 10 of 1,000 shuffles do as well, exactly at the limit |

- **Survivor:** passes the checks and is seen again in data that the search never read. **Unproven:** passes, but there is no such data, or too little. **Rejected:** fails a check.
- **The same checks were run on controls.** They reject all 12 known false positives, one of them only just, and 2 of 24 known planets by mistake.
- **The chance of a false positive** comes from [TRICERATOPS](https://github.com/stevengiacalone/triceratops), which assumes that the dip is real. That is why it is low even for TIC 92350382, which is rejected. "With Gaia DR4" uses what Gaia says about companion stars, and leaves out the neighbours that the pixels exclude.
- **What a survivor still needs:** a spectrum and a sharp image, from a telescope on the ground. No light curve can replace them.

## Something pulls on the star of the best signal

![The curved path of TIC 155565608 and what can cause it](results/ruleout/pull.png)

*Left and centre: how far the star strays from a straight path. Right: planets that explain it, darker is more probable.*

Gaia's data release of December 2026 lists TIC 155565608 among the stars whose path is curved, so something unseen pulls on it. If that is a small star, the planet could belong to it and be larger than it seems. `src/ruleout/hidden.py` compares every possible companion with Gaia's single positions, speeds and sharp image of the star.

- **What pulls is most likely a second, giant planet** of 0.5 to 3.5 Jupiter masses. It is a candidate too: Gaia watched for 5 years, less than its likely orbit.
- **Gaia excludes 93% of the companion stars that could have been there.** With that, the chance that the signal is not a planet of this star falls from 34% to 4%.
- **The fit was tested on the controls.** Among 43 stars it finds a curved path for two, the same two as Gaia.
- This part was written after the checks, so no verdict depends on it.

A draft paper is in [`paper/`](paper/paper.pdf). ExoFOP, the site where astronomers follow up candidates, has only accepted candidates published in a peer-reviewed journal since August 2026. The upload file is ready in [`paper/exofop/`](paper/exofop), and nothing has been sent.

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

To see a signal with none of this project's methods, `simple_look.py` takes NASA's light curves, removes a running median and stacks the predicted transits:

```bash
python src/simple_look.py 155565608 3.903728 3346.9483 look.png
```

The dip shows for the three survivors: 272 ppm against a scatter of 47 for TIC 155565608, 2,339 against 273 for TIC 34518642 (`1.168172 3201.3043`) and 285 against 61 for TIC 220473814 (`4.879211 2602.4285`).

## What the numbers do not show

- **At a 1% false alarm rate the lead is not proven:** 32.4% against 30.8% for the Gaussian process, 95% interval of the difference −0.9 to +6.1 points. If stars with known signals stay in the control sample, the Gaussian process is slightly ahead, also within chance.
- **On the 272 known candidates of the sample the two tie:** each finds 257, the running median 234, each above its own threshold at 5% false alarms.
- **The main number changed once.** The plan first compared the methods at 1%. It moved to 5% after the 400-star pilot and before the final test ([`docs/plan.md`](docs/plan.md)).
- **The threshold of the blind search was lowered after the test,** from 11.6 to 7.1, by leaving out control stars where NASA reports the same signal. The nine signals above score between 7.3 and 8.4, so none passes the planned threshold.
- **The search is incomplete above 10 days.** Its trial periods are too far apart there, an error found after the search. With closer periods on 500 of the test stars (`fine_grid.py`), the network finds 31.2% of the planets above 10 days instead of 27.5%. Over all periods it finds 46.0% instead of 45.4%, and its lead over the Gaussian process is 6.8 points instead of 5.6. The 57,276 stars were not searched again.
- **Half of sectors 97 and 98 was not searched.** They last about twice as long as the others, and `src/lc.py` keeps the first 29.2 days. This touches 2,183 of the 178,750 light curves, on 2,016 stars. It was found after the search.
- **The vetting rules were tuned on 255 official candidates,** of which they keep 233. Twenty signals were rejected by eye, without a second reader.
- **"In no source checked" is not "new".** Papers, ExoFOP, Zenodo and the public code of about fifteen other searches were read. Most of the table of [NEMESIS II](https://arxiv.org/abs/2611.21758) is not public yet.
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
- `data/models/`: the two trained networks. Each star is searched by the one trained on the other half of the sample.
- `data/*.parquet`: the star list, the raw output of the final test, NASA's own signals and the table of each check. `results/`: the candidate table.
- `src/ruleout/`: the thirteen checks in the order of the plan, and the search for hidden companions. `results/ruleout/`: their results.
- `docs/`: the plans written before the final test and before the checks, the log of the test, and the search code as it was frozen (`docs/frozen`).
- `paper/`: the draft paper and the ExoFOP file, built from `results/`. `arxiv.sh` collects the sources for arXiv.

`pytest` recomputes the published numbers from the tables, checks that the search code is still the frozen one, and finds a simulated planet with each method.

## Rebuilding everything

Scripts run from the root of the repository.

```bash
python src/list_lc.py             # every light curve in NASA's bucket
for i in 0 1 2 3; do python src/headers.py $i 4; done
python src/sample.py              # the two tables that define the sample
modal run src/modal_build.py      # 178,750 light curves
modal run src/modal_pack.py       # two halves of the stars, 12 GB in all
modal run src/modal_train.py --minutes 60 --tag final --folds 0,1 --over '{"K": 16, "lr": 0.002}'
modal run src/modal_eval.py --n 1500 --folds 0,1 --tag final --seed 2 --methods net --out data/final_net.parquet
modal run src/modal_eval.py --n 1500 --folds 0,1 --tag final --seed 2 --methods med,gp --out data/final_classic.parquet
python src/score.py data/final_net.parquet data/final_classic.parquet
python src/fine_grid.py run 500 && python src/fine_grid.py score   # the test again with closer periods, 45 minutes on 4 cores
modal run src/modal_search.py     # then the checks above
```

The checks run on an ordinary computer: `src/ruleout/run_all.sh` goes from the downloads (about 25 GB) to the tables of the paper.

The whole project cost 9.05 USD on Modal. The checks need the light curves in `data/pack`. The official lists (`data/cat`) are not included: `catalog.py` says which ones it reads. A few joins between the tables of the checks were made by hand and have no script. `modal_eval.py`, which launches the final test, was edited just before the test started, after its checksum was taken, so it is not among the frozen files.

## Licence

The acknowledgments of the paper say how generative AI was used. The code is under the [MIT licence](LICENSE); the paper, figures and tables are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The light curves, pixels and catalogues belong to the TESS, Kepler, Gaia and ZTF archives.
