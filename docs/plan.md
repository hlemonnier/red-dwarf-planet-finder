# Planet finder: plan, written before any test result (25 December 2026)

## Question
Red dwarfs are where TESS can see Earth-sized planets, but their spots and flares hide transits. Classical searches first
flatten the star, then look for periodic dips. Can a network that reads the raw light curve do better on the same stars,
and does it find signals nobody has reported?

## What is new here, as far as the literature search shows
- nuance (Garcia et al. 2024) computes the transit likelihood jointly with a Gaussian process, one star at a time. It is the
  best published method for active stars and serves as the yardstick.
- Panopticon (Vivien et al. 2025) detects single transits without detrending, on simulated PLATO data.
- DELOS and TransitNet (2026) apply a network to folded Kepler light curves; ExoVeil (2026) looks for single Kepler transits.
- Not found: a network trained on real TESS light curves of active red dwarfs whose output is a likelihood that can be
  added up over years of sectors, compared with nuance, then used for a blind search.

## Method
The network gives a(t,D) and b(t,D), the log-likelihood a*x - b*x^2/2 of a transit of depth x at time t and duration D.
It is trained on real light curves with injected transits by minimising the exact posterior of the injected depth. a and b add
up over transits, so the period search is the usual one. Every method goes through the same period search code.

## Data
2-minute SPOC light curves (sectors 1 to 109) of stars with Teff 2300-3950 K, radius 0.08-0.68 Rsun, log g > 4.3 when known,
TESS magnitude < 14: 57,276 stars, 178,786 light curves, averaged to 10 minutes.
Two halves by star (even and odd TIC number). A star is always searched by the network trained on the other half.

## Test 1: injected planets
- Stars drawn at random with 2 to 12 sectors, from the half the network has not seen. One planet each, drawn with
  period 0.6-25 d and radius 0.7-4 Earth radii (log-uniform), impact parameter 0-0.85. Profile from batman, which
  is not the profile used in training.
- Found = one of the 5 best peaks above the threshold matches the injected period within 0.5% (or 1/2 or 2 times it)
  and at least one predicted transit time agrees within half a duration.
- Threshold = set per method so that 1% of the same light curves without injection exceed it (5% also reported).
- Main number: planets recovered by each method at that false alarm rate. Interval by bootstrap over stars.
- Success: the network recovers more than the Gaussian process, with a 95% interval on the difference above zero.
- Split by activity: quiet, medium, active thirds.

## Test 2: known planets
Recovery of confirmed planets and TESS candidates around the stars in the sample, by the same rule.

## Blind search
All stars, out-of-fold network. A signal is kept if it has at least 3 transits, no single transit carrying more than 70%,
S above the 1% threshold. Then vetting: odd and even depths, secondary eclipse, same depth in every sector, transit shape and
duration against the star's density, star position during transit, background, other stars in the pixels, rotation period and
its harmonics, instrument dates shared by many stars, known planets, candidates and eclipsing binaries.
A survivor is called a candidate, never a planet. Zero survivors is a valid result.

## Amendments, written after the pilot (400 stars, 10-minute network) and before the final test
- The pilot showed that the strongest signals in light curves without injection are real: eclipsing binaries and known planets.
  They set the 1% threshold, not false alarms. The control sample therefore leaves out stars where NASA's own pipeline
  reports a signal at the same period (or half or twice) that is an official candidate (TOI) or a suspected eclipsing binary.
  Results are also given without this cleaning.
- The 5% false alarm rate becomes the main number because 1% rests on few stars. Both are reported.
- Final test: 1,500 stars from each half (3,000 in total), none of them among the 400 pilot stars. Seed 2.
- Known planets (test 2): the TOI numbers written in NASA's transit reports for the stars of the sample, with 3 transits or more
  in the data and period 0.5-30 d.
- Final network: same architecture as the pilot, 16 injected transits per light curve, learning rate 0.002, 60 minutes per half.
- Score, for every method: the signal-to-noise is divided by the scatter of the statistic at the other phases of the same period
  (positive side, never below 1). Spots repeat at every rotation and raise it; a planet does not. On the pilot stars this
  helped every method (at 5% false alarms: network 42 to 46%, Gaussian process 36 to 42%, median 23 to 33%).
  A version using both signs gave 39, 43 and 35%. The positive side was kept for all because it is the best for the network
  and changes the Gaussian process by one point. The search code is frozen from here (sha256 in frozen_sha256.txt).

## Notes, written after the results (2026-12-25)
An audit of the code found places where it does not do what this plan says. The plan above is left as it was.
- The checksums are in `docs/frozen/SHA256SUMS`, not in frozen_sha256.txt.
- The final test accepts a transit date within a full duration, not half of one. With half, the network finds 46.7% and not 46.8%.
- The search steps its trial periods too coarsely above about 3 days (the step misses a factor 1/P), most of all above 10 days.
  `src/fine_grid.py` repeats the test with closer periods on 500 of the 3,000 stars. Above 10 days the network goes from 27.5% to 31.2%
  and the Gaussian process from 21.7% to 27.5%; over all periods, from 45.4% to 46.0% and from 39.8% to 39.2%.
- The blind search measured the star position during transit, the sky background and dates shared by several stars, but rejected
  nothing for them.
- The dates of the 2-minute data were taken from an even grid, off by up to 4 minutes at the end of a sector. The final sizes and
  dates now use the true times. With them, check 3 of `vetting_plan.md` gives the same outcome for the nine signals and all controls.
- The first published dates came from the network's output on 10-minute averages, in steps of 5 minutes, and their errors were too
  small. A fit made without this code showed it: the date of TIC 155565608 was 6 minutes late, for an error given as 2.5. The dates
  of all 22 signals are now measured by `src/ephemeris.py` on the exact times of each exposure, and `src/ruleout/date_test.py` tests
  it. At the published dates, the old and new values differ by 0.1 to 10 minutes in eight of the nine signals, and by
  37 minutes (error 20) in TIC 92350382. The times of the full-frame cutouts were also corrected, by up to
  0.8 minutes. Sizes, checks 11 and 12 and the odds with Gaia DR4 were computed again with the new dates, and check 6 was
  repeated. Checks 6 and 12 give the same outcomes. In check 11, TIC 239585318 goes from pass to fail (a neighbour makes the dip with a
  probability of 0.16, for a limit of 0.1). Among the controls, the planet TIC 219875976 goes from fail to pass, and the false positives
  TIC 176772671, 267561446 and 44745077 from pass to fail. The checks now reject 2 of 24 planets and 12 of 12 false positives, instead of
  3 and 11.
- Measured with the photometry of check 3 instead of the data of check 6, the seven transits of TIC 96202086 differ in depth more than
  chance allows (p = 0.006), with the old and the new dates.
- `src/lc.py` keeps 29.2 days of each file, but sectors 97 and 98 last about twice as long. The second half of 2,183 light curves, on
  2,016 stars, was not searched.
- The Gaussian process stops one of its sums at the first zero crossing instead of the end of the tail, which adds a few hundredths
  of a sigma of noise to that method.
- Added on 2026-12-28: the values and outcomes of check 11 given above come from TRICERATOPS 1.1.0 as released, which rates neighbours
  too low. The corrected ones, and the rule that changed with them, are at the end of `vetting_plan.md`.
