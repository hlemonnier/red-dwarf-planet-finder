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
