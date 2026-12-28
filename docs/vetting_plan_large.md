# The thirteen checks on the seven signals around Sun-like stars

Written on 26 December 2026, 09:56 UTC, before the runs described here.

This plan is not blind like the first one (`vetting_plan.md`). The search of the 278,071 stars had already put most of these signals through an earlier version of the same checks, and their results are known: every signal reappears in sectors that the search never read, TIC 233711812 is matched by 2 of its first 408 shuffles, the star of TIC 178807399 is probably double, and NASA's light of TIC 806647328 is corrected with a wrong share. What had never been computed: any check of the signal at 2.337 days, the odds of the four signals of TIC 806647328, the shuffles of TIC 178807399 and TIC 806647328, check 3 of TIC 233711812 with this code, and the dates of all seven with `ephemeris.py`.

So nothing is chosen here to suit the results: the limits are those of `vetting_plan.md`, word for word, and every signal goes through every check again, with the code that the nine red dwarf signals went through.

## Signals

| TIC | Period (days) | How the search found it |
|---|---|---|
| 263971927 | 4.340 | main list |
| 610481 | 7.767 | main list |
| 408248459 | 9.539 | main list |
| 178807399 | 5.985 | main list |
| 806647328 | 5.891 | second pass, with the two stronger signals of the star removed |
| 806647328 | 2.337 | afterwards, in a closer look at the star with its three other signals removed |
| 233711812 | 2.928 | second list, signals between 6 and 7 that reappear in unread sectors |

The two stronger signals of TIC 806647328, at 2.861 and 6.828 days, were public before (ExoMiner++ 2.0). They go through the checks too, but are not counted among ours.

## What differs from the first study, fixed now

1. **Durations and masses.** Nine durations up to 14 hours instead of six, and the mass of the star from its temperature and gravity instead of its radius alone (`stars.py`). Red dwarfs keep their rule.
2. **Several signals on one star.** In every check of a signal of TIC 806647328, the transits of the three others are masked. The candidate that others posted on TIC 408248459 at 3.29 days is masked in checks 2 and 8, as in the first study.
3. **Wrong share of light.** For TIC 806647328, NASA's correction for the light of neighbours is undone and replaced, sector by sector, by the share measured on the pixels with NASA's own response and Gaia's stars. The depths are given for one of the two twins.
4. **Check 9, background star.** Where the star has moved less than 4 arcseconds since the old plates, the check says "not tested", as before.
5. **Check 10, chance.** 1,000 shuffles for each signal, compared with the score of the signal in the searched data. Same limit: fails if more than 1% do as well.
6. **Check 11, odds.** 100,000 draws and five repeats, with every neighbour of the TESS catalogue. Fails above 0.5, or above 0.1 for a neighbour.

## Verdict

The same as before: rejected if one check fails, survivor if check 3 passes and none fails, unproven if check 3 cannot pass. A signal that fails is reported as rejected, whatever was said about it before.

## Controls

The first study tried its checks on 24 known planets and 12 false positives around red dwarfs. The same is done around Sun-like stars, drawn at random from what the large search found with a score between 7 and 13. They do not change the limits.

**Added on 2026-12-28:** the rule of check 11 changed after the results, for both kinds of stars, because of an error in TRICERATOPS. The reason, the new rule and what was known by then are at the end of `vetting_plan.md`.
