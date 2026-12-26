# Large search: plan, written on 25 December 2026 before the network is trained and before any result

## Sample
Every star with TESS 2-minute data (sectors 1-109), 3950 < Teff < 7500 K, radius < 2.2 Rsun, Tmag < 14 in the light curve headers:
278,071 stars, 775,556 light curves. None is in the red-dwarf search. 151,000 of them were observed in one sector only.

## What is different from the red-dwarf search
- Durations up to 14 h (nine instead of six), because these stars are larger and long orbits are wanted.
- The two networks start from the red-dwarf ones and are trained further on about 90,000 light curves of this sample each.
  A star is still searched only by the network that never saw it (even / odd TIC number).
- Period search with a grid fine enough at long periods (error found in the first search), an exact rule to skip hopeless periods, and
  a cap on the evidence of one event instead of masking and starting again.
- Three strongest single events of each light curve are kept, and the strongest dip of a plain box filter.

## Test, on stars of the half that the network has not seen
A. Periodic planets: 1,000 random stars, one planet each, P 0.5-30 d and at least 3 transits in the data, radius 1-8 Earth radii
   (both log-uniform), impact parameter 0-0.9, batman profile.
B. The same on 1,000 strongly variable stars (upper fifth of variability on 3-hour scale compared with the white noise).
C. One single transit per star, radius 2-10 Earth radii, orbital period 30-500 d, on 1,000 random light curves.
Methods: network, running median + box filter (12 h and 3 day windows), and on 300 stars of A and 300 of B the Gaussian process of the first study.
Threshold of each method: 1% (main) and 5% of the same stars without injection exceed it, stars with a known signal at that period left out.
A result counts as better when the 95% bootstrap interval of the difference is above zero.
If the network does not beat the median filter on B, the search of variable stars is reported as such, without claim.

## Blind search: periodic
1. Threshold: the same search on 10% of the stars with their light curves cut in half-day blocks and shuffled. S is set where chance
   gives at most one signal per 10,000 stars after the automatic rules, and never below 7.
2. Rules of the first search (vet.py, select_c.py: odd/even, second dip, depth per sector, rotation, duration, radius < 16 Earth radii,
   seen by a classical method, shared dates), then the pixel test.
3. Lookup in known/ (official lists, NASA detections, eclipsing binaries) and unofficial/ (papers, Zenodo, GitHub), by period and by date.
4. What is on no list: every sector available, including full-frame images not used by the search, then a page read by eye.
## Blind search: single events and pairs
mono/PLAN.md and mono.py as frozen by the red-dwarf run: S >= 7 for one event, S >= 6 for each of two, systematics from all events with S >= 4.
Asteroid test and pixel test are compulsory.

A survivor is called a candidate, never a planet. Zero survivors is a valid result.

---
# Amendment 1, 25 December 2026, 22:11 UTC
Written after one of 647 shards (642 control stars, counts only), before any signal of the blind search was opened.
- The shuffled control still contains real dips: an eclipsing binary cut in half-day blocks gives chance alignments with S up to 20. Stars on an official list
  (planet, TOI, CTOI, eclipsing binary) are therefore left out of the control and of the blind search alike.
- The planned threshold (chance gives at most one signal per 10,000 stars after the rules) stays, computed on the other control stars. Signals above it are **tier A**.
- Signals between S = 7 and that threshold are **tier B**: they are kept only if, in 1,000 shuffles of the star's own light curves with the signal's own transits
  blanked, at most 1 reaches the same S. Tier A signals get the same test, for information. Tier B is reported as weaker, whatever its look.
- The search runs on this machine from the network outputs, not on Modal. Same code, same files.

# Amendment 2, 25 December 2026, 22:26 UTC
After an independent review of the code on the first 20 of 647 shards (counts and known planets only; no unlisted signal opened).
- Second pass: when a star has a signal with S >= 7, its transits are removed and the search runs again, up to three times, in the real data and in the control.
  Without it the five peaks kept were often five aliases of one signal, and second planets were lost (TOI-421 b, TOI-5398 c).
- Sectors 97 and 98 last up to 58 days and only the first 29.2 days were read (5,744 light curves, 5,074 stars). These stars are read again in full and searched again.
- Single dips: a dip is not discarded as part of a periodic signal when it is stronger than 0.8 times that whole signal; hosts of confirmed planets
  that are also on an eclipsing binary list are kept.

# Amendment 3, 25 December 2026, 23:35 UTC
Pixel limits, taken from the single-dip run (mono.PIX) before any unlisted signal was opened: a signal is rejected when another catalogue star explains the difference
image better by chi2 > 9, when the dip sits more than 15 arcsec away with chi2 > 16, or when it is not seen (signal-to-noise below 3). Up to three sectors per signal.
Check on 80 confirmed planets recovered by this search, drawn at random: 71 pass (89%). The limits were not changed after that check.

# Amendment 4, 25 December 2026, 23:55 UTC
After looking at four unlisted signals: all four were aliases of a stronger signal on the same star (the first pass keeps five peaks). Only the strongest peak of the
first pass is kept now, plus the signals of the second pass, in the real data and in the control.

## Amendment 5, 26 December 2026, 01:13 UTC, at 364 of 646 shards

Written after looking at about 80 pages of unlisted signals of the first half; the limits below were set on known planets, not on them.

1. A signal is a **periodic variable star**, not a transit, when its dip lasts longer than 1.3 times the longest transit possible around that star plus 0.35 hours, when the search statistic varies by more than 2.2 at the other phases of the same period (for signals with S below 30), or when that measure cannot be made because the dip fills the orbit.
2. A signal is **already known** when more than half of its evidence falls on the dates of another listed signal of the same star (`explain.py`). Found because the planet TOI-266 c came back at a wrong period of 20.7 days.
3. What is left is looked at one page at a time, then goes through the thirteen checks of the red-dwarf study (`check/`), with the same limits.

## Amendment 6, 26 December 2026, 01:50 UTC, at 448 of 646 shards

1. The shuffled control shows that chance makes about as many unlisted signals with S from 7 to 10 and periods above 10 days as the real data holds. A signal in that range that has no unread sector is therefore **unproven**, whatever the other checks say.
2. Every unlisted signal goes through a test on **sectors that the search never read** (`unseen2.py`: QLP, TESS-SPOC and our own full-frame light curves), with all the periods that the 2-minute data allow. The probability is the share of wrong phases that do as well. It was tried on 86 signals before this was written.
3. (Tried on 50 of these signals before the limits were written.) The same test is extended to the first peak of every star with S from 6 to 7, a period above 1 day, three dips or more and no dip carrying over 60% of the evidence (`unseen3.py`). Limits, fixed now: probability below 1/1,500 with 1,500 wrong phases, gain at least 1.5 times the best wrong phase, depth within 3 sigma of the searched data. What passes then goes through the shape rule, the lists, the pixels and the thirteen checks.

## Amendment 7, 26 December 2026, 02:35 UTC, at 533 of 646 shards

1. The unread test of the weak first peaks (amendment 6, point 3) is run only where it can succeed: expected strength in the unread sectors of 3 or more, taken as 0.75 S sqrt(unread sectors / read sectors), with the unread sectors counted from the 2-minute stars within 0.6 degrees (`weakprep.py`). Written before any result other than the 50 already seen; it keeps 56% of the weak peaks. The limits of amendment 6 do not change.
2. A control on 80 officially listed signals with S from 7 to 13 shows what these limits cost: 70 have unread sectors, 22 pass all three limits (31%), 35 have a probability below 1/1,500 (50%). So a signal that fails is **not** rejected by this test, only unconfirmed.
3. Signals written in other people's JSON files now count as already reported (`jsonscan/`): the tables had missed them, and TIC 306257886 was one.
4. Every candidate also gets Gaia's signs of a double star (`ipd_frac_multi_peak`, RUWE in DR3 and DR4).

## Amendment 8, 26 December 2026, 02:53 UTC, after 495 of the 2,669 weak signals

Of 495 tested, 20 have a probability below 1/1,500, where chance alone gives 0.3. Seven of them pass the three limits. The third limit (1.5 times the best wrong phase) therefore sets aside mostly real signals. The limits stay as they are for the main list. The signals that miss only that limit go through the same later checks and are reported apart, as a second list. This was decided after seeing these 495 results.

## Amendment 9, 26 December 2026, 10:35 UTC, after the result was delivered

1. The list of weak signals of amendment 7 was drawn when 517 of the 632 finished shards existed, so 602 weak signals of the other shards were never tested. They get the same test with the same limits now (`src/large/weak_select.py`, `unread.py`). When this was written, 214 of them were done and 5 had a probability below 1/1,500; none had been looked at.
2. Check 10 (shuffles) is made again for all seven signals in the same way, 1,000 shuffles without an early stop, in two versions: with the signal's own transits left in, as for the red dwarfs, and with them blanked, as amendment 1 says. The limits do not change: at most 10 of 1,000 for the first (docs/vetting_plan.md), at most 1 of 1,000 for the second (amendment 1). TIC 610481 is shuffled with sector 98 read whole; the earlier number used its first half only.
3. The checks are also run on 24 confirmed planets and 12 known false positives of this search, drawn at random before any of their checks was made (`results/large/controls_draw.csv`).
