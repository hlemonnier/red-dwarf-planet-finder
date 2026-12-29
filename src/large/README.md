# Search around Sun-like stars

Same idea as for the red dwarfs, on 278,071 stars from 3,950 to 7,500 K: the network reads the raw light curve, a classical period search adds up its answers. The plan and its nine amendments, each with its date, are in [`docs/plan_large.md`](../../docs/plan_large.md). Every number of the text is in [`results/large/`](../../results/large).

Run everything from the root of the repository. `data/large/` holds the downloads and is not in git, apart from the six small tables that the checks of `src/ruleout/` read.

## Recheck the reported stars

Use the [project environment](../../README.md#recheck-the-scores-offline) from the root of the checkout. To verify the saved results without downloading observations, run `python -m pytest -q tests/test_large.py tests/test_ruleout.py`.

To rebuild the neural-network evidence used by the follow-up, run the command below. It downloads the light curves listed in `data/large/todo.parquet` for the six stars, uses the FGK network trained on the other half of the sample and preserves the second half of long sectors 97 and 98.

```bash
SEARCH=large python src/ruleout/network.py
```

The six files under `data/large/ruleout/out/` contain the observation times and all nine trial durations. This step uses the published weights. The test in [test_ruleout_rebuild.py](../../tests/test_ruleout_rebuild.py) compares both ways of rebuilding a star from the same input, including the survey’s intermediate rounding.

To check the seven signals, work in a separate checkout. The command replaces `results/large/shuffles.csv`. It can read the six files above and the bundled `targets.parquet` without rebuilding the survey.

```bash
python src/large/shuffle.py 1000 2
```

The first argument sets the number of draws per signal and version. The second sets the number of worker processes. For a short check, use `7 2` and expect fourteen rows with seven draws each. Only the full 1,000 draws count toward the published decision rule. If the observations or stellar parameters change, rerunning the command recomputes the affected draws. A missing peak stops the comparison.

Compare the measured scores in the `S` column with the [published table](../../results/large/shuffles.csv). A CPU rebuild of the six stars matched all seven scores to two decimal places. The largest absolute difference before rounding was 0.00033.

## What you need first

The full survey requires the following additional inputs.

| File in `data/large/` | What it is | Where it comes from |
| --- | --- | --- |
| `stars.parquet` | position, brightness, radius, temperature and gravity of each star; `dwarf` marks 2,016 red dwarfs read again for sectors 97 and 98 | headers of the 2-minute light curves in NASA's public bucket |
| `light_curves.parquet` | star, sector and address of every 2-minute light curve | listing of the same bucket, sectors 1 to 109 |
| `lists/official.parquet`, `lists/nasa_signals.parquet` | planets, TOI, CTOI, eclipsing binaries; signals of NASA's own search | NASA Exoplanet Archive, ExoFOP, MAST, 25 December 2026 |
| `lists/unofficial.parquet`, `raw_peaks`, `unsorted`, `json_github`, `json_zenodo` | what papers, Zenodo records and GitHub repositories list | collected on 25 December 2026 |
| `lists/sources.csv` | name, author, address and date of each of these sources | Zenodo and GitHub, 29 December 2026 |

The two networks are `data/models/large_0.pt` and `large_1.pt`. Network 0 is trained on stars with even TIC numbers and searches the odd ones, and the reverse.

## Steps

| Step | Program |
| --- | --- |
| Light curves, training, network (Modal, needs a graphics card) | `modal run src/large/modal_large.py --stage build`, then `train`, then `infer` |
| Injection test | `inject.py sample`, `inject.py A net,med12h,med3d 1000` (and `B`, `C`, `gp`), `inject_score.py` |
| Period search, second pass, shuffled control | `local.py 4`, then `long_sectors.py 4` for the stars of sectors 97 and 98 |
| Automatic rules and threshold | `select_rules.py` |
| Official lists and pixel test | `pixel_test.py` |
| Other people's lists | `reported.py` |
| Test on sectors that were never read | `unread.py in.parquet out.parquet 4` |
| Weaker signals (S from 6 to 7) | `weak_select.py`, `unread.py`, `weak_vet.py` |
| Second look at TIC 806647328 | `second_look.py` |
| Shuffles of the seven signals (check 10) | `shuffle.py 1000 3` |
| Known planets and false positives for the checks | `controls.py` |
| Tables of `results/large/` | `tables.py`, then `reported.py names` for who else reported each signal |

To follow one star, `star_data.py signals.csv folder` downloads its light curves and writes what the network says about each moment, and `explain.py signals.csv folder` tells whether its dips belong to a planet that is already listed.

## Who else reported a signal

[`reported_by.csv`](../../results/large/reported_by.csv) has one row for each signal and source: who, where, since when, their period and what they call the signal. The column `reported_by` of `unlisted.csv` has the names only.

- The entries were read automatically, except for five added by hand (`BY_HAND` in `reported.py`). Open the link before you rely on one.
- A source in the list did not always claim a planet. `their_label` tells a candidate from a rejection or a detection without a verdict.
- The date of a GitHub repository is the day it was created, so the entry itself can be more recent.

If your work is missing or wrongly described, please open an issue.

## Where the code differs from the run

The search ran on 25 and 26 December 2026 with the files in [`docs/frozen/large/`](../../docs/frozen/large). `hashes_at_the_start.txt` holds the hashes taken at the start of the blind search; `lcfast.py`, `vetrun.py`, `durs.py` and `local.py` changed 15 minutes later, for the reasons of amendment 2, before any signal that is on no list was opened. The files here are the same methods without the paths of the machine. They were run again on the stored results and give the same numbers: the shards, the evidence of three stars bit for bit, the 5,352 signals after the rules, the 562 on the right star, the injection test and the strength of 15 signals in unread sectors. `modal_large.py` was not run again.
