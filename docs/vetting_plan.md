# Trying to rule out the nine signals

Written on 25 December 2026, before any of the checks below was run on the nine signals. What was already known at that point: the results in `README.md`, the forward test on QLP light curves (`data/`, six of the nine), and what other people have posted on the same stars.

The aim is to rule signals out. A signal that survives is still a candidate, never a planet.

## Signals

257433294 (5.345 d), 257484286 (6.195 d), 239585318 (1.984 d), 220473814 (4.879 d), 96202086 (15.795 d), 92350382 (12.881 d), 155565608 (3.904 d), 27305542 (2.142 d), 34518642 (1.168 d).

## Controls

- **Real planets:** the 24 confirmed or known planets of the official TOI list that the same search found with a score below 13.
- **Impostors:** the 12 signals of our list that follow-up observers have since marked as false positives.

The controls go through the same code with the same settings. They say how often each check rejects a real planet and how often it catches an impostor. They do not change the limits below.

## Checks and limits

1. **Already posted.** The same star with the same period, or a simple fraction of it, in a public source. This says who was first, not whether the signal is real.
2. **Not a mix of other signals.** The transits of every other signal posted on the same star are masked. Fails if fewer than three transits are left, or if the signal-to-noise falls below 75% of what the remaining data should give.
3. **Unseen data.** Sectors that the search never read, measured with our own photometry from the full-frame pixels (TESScut). The dates are fixed by the 2-minute data. The probability is the share of 1,000 wrong phases that do as well. Passes if p ≤ 0.01 and the depth agrees with the search within 3 sigma. Fails if p > 0.05 although the expected signal-to-noise is above 4, or if the depth disagrees by more than 3 sigma. Otherwise it is undecided.
4. **Raw brightness.** The same transits in the raw aperture sum of the 2-minute pixels, without NASA's correction. Fails if the depth is below half of the corrected one by more than 2 sigma.
5. **Which star.** One dip on one star, fitted to the difference images of all sectors at once with NASA's pixel response, for the target and for every Gaia star bright enough to make the dip. The noise comes from the same fit at wrong phases. Fails if another star is preferred by more than 2 sigma, passes if every star further than 10 arcseconds is excluded by 3 sigma, otherwise undecided.
6. **Transit by transit.** Fails if one transit carries more than half of the signal when there are five or more, if the depths scatter more than chance allows (p < 0.01), or if the first and second halves of the data differ by more than 3 sigma.
7. **Instrument.** Transits within half a day of a gap, within one duration of a thruster firing, or with a background jump are dropped. Fails if the signal-to-noise that is left falls below 75% of what the remaining data should give.
8. **Two stars.** Fails if odd and even transits differ by more than 3 sigma, or if there is a second dip above 4 sigma. Gaia: RUWE above 1.4, or a solution as a double star, is a warning.
9. **Background star.** Old photographic plates show the place where the star is today before it moved there. Fails if a star bright enough to make the dip sits there. Not tested if the star has moved by less than 4 arcseconds.
10. **Chance.** The star's own data are cut in half-day blocks and shuffled 1,000 times, and searched again. Fails if p > 0.01.
11. **Odds.** TRICERATOPS compares a planet with every kind of eclipsing pair. Fails if the false-positive probability is above 0.5, or the probability that a neighbour makes the dip is above 0.1.

## Verdicts

- **Rejected:** fails at least one check.
- **Unproven:** fails none, but check 3 did not pass, or could not be made.
- **Survivor:** fails none and passes check 3.

Only a survivor that nobody has posted is prepared for ExoFOP as ours, and nothing is sent without approval. For a signal that others posted first, the credit is theirs.

## Addition: two more checks with new archives

Written on 25 December 2026 at 11:00 UTC, when the Gaia and ZTF archives became reachable. The results of checks 1 to 9 and 11 on the nine signals were known by then, and check 10 was still running. No data of Gaia DR4 or ZTF on these stars had been looked at.

12. **Neighbours that vary.** For every Gaia star that check 5 does not exclude by 3 sigma and that is bright enough to cause the dip, its own brightness measurements (Gaia DR4 epochs, ZTF) are folded on the period of the signal. Fails if the star dims at the predicted dates by more than half of the eclipse it would need, at more than 3 sigma. The star is cleared if the eclipse it would need is excluded by 3 sigma. Otherwise it stays possible.
13. **Companions of the target in Gaia DR4.** Fails if DR4 gives the target an orbit or an eclipse at the period of the signal or at twice this period, or if its epoch radial velocities follow that period with the speed of a companion above 13 Jupiter masses at more than 4 sigma. A RUWE above 1.4, an acceleration, a double-lined spectrum or a new source within 2 arcseconds is a warning. A steady speed gives the heaviest companion still allowed, at 3 sigma.

Check 13 is also run on the controls. Both checks can only reject: passing them does not turn an unproven signal into a survivor.

## Changed after the results (2026-12-28)

Everything above is as it was written before the results. This part was not.

**The error.** TRICERATOPS 1.1.0 rates each neighbour too low, by the ratio of its light to that of the target ([issue 51](https://github.com/stevengiacalone/triceratops/issues/51)). The likelihood of each star holds one factor 1/σ, and the package divides σ by the share of light of the star. Two smaller errors were put right with it: the prior of the period, which the package no longer applies since June 2022 (issue 53), and the second eclipse of a pair, computed too deep, which threw pairs out (issue 58). `src/ruleout/odds.py` holds the three corrections.

**What it does to check 11.** The limits were set for the value with every neighbour. With the error, a neighbour hardly counted, and nearly every signal met them. With the correction, 13 of the 14 signals computed when this was written are above the limit of 0.1 for a neighbour, including ones whose neighbours the pixels exclude by more than 7σ. The value then says which stars are near, not which star makes the dip.

**The rule from now on.** Same limits, 0.5 and 0.1, for the value without the neighbours that check 5 excludes by 3σ and without the companions that Gaia would have seen. This second value was computed from the start, for every signal and every control, and it is in `verdicts.csv` as `fpp_after` and `nfpp_after`. The outcome of the rule as first written is kept next to it, in the column `odds as first written`.

**What was known when the rule changed.** The corrected odds of 14 of the 18 signals (for TIC 155565608, only the value with every neighbour), and of six false positives among the FGK controls (issue 51 alone). For the signals, the new rule rejects TIC 220473814, which had survived, and TIC 233711812, which check 10 had already rejected. It passes TIC 610481 and TIC 239585318, which check 11 alone had rejected. The other 66 controls were not computed yet. The rule will not change again with their results.

**An error of ours, found while the controls ran.** The second value matched Gaia's stars with the TESS catalogue by their distance to the target. That catalogue gives the places of the year 2000, so a neighbour was missed when the target had moved by more than 2.5 arcseconds since. The places of 2000 are now used for both. Among the signals it adds one neighbour, 14 arcseconds from TIC 96202086, that check 5 excludes by 2.98σ, just under the limit of 3. In crowded fields the same error also paired some neighbours with the wrong star of the catalogue; no verdict changed in the seven FGK controls concerned.

**What the controls say.** All 72 were computed after the rule was written, six of them for the second time, and the rule was not touched again.

| | red dwarfs, 24 planets | 12 false positives | FGK stars, 24 planets | 12 false positives |
| --- | --- | --- | --- | --- |
| fail check 11, new rule | 1 | 10 | 1 | 12 |
| fail check 11 as first written, corrected odds | 11 | 11 | 10 | 12 |
| rejected by any check, new rule | 2 | 11 | 8 | 12 |
| rejected by any check, check 11 as first written | 12 | 12 | 14 | 12 |

The false positive that now passes is TIC 176772671 (NGTS J0930-18), a star of 85 Jupiter masses with the size of a giant planet. Its first rejection blamed a neighbour, which was the wrong reason.

## Two earlier detections found later (2026-12-29)

Check 1 had missed two entries of [eumemic/exoplanets](https://github.com/eumemic/exoplanets). TIC 155565608 at 3.9037 days is in their table of false alarms since 10 October 2026, set aside because a star within 15 arcseconds could make the dip. TIC 34518642 at 1.1682 days is in their table of tested signals since 8 October 2026, where it failed one test. Neither is among their candidates, so the outcome of check 1 does not change, but the detections came first and are now credited.
