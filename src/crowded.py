"""Stars with several signals, and light that NASA corrected with a wrong share.

busy() masks the transits of the other signals of a star, so that every check of one signal is blind to them. scale() replaces the share of the
aperture's light that NASA gives to the target (CROWDSAP) by the one measured on the pixels. Both change nothing for the other stars."""

import json, os

import numpy as np

import stars

FILE = (
    stars.FOLDER + "crowded.json"
)  # star -> its signals (period, date, hours to mask on each side) and shares by sector
STARS = {int(k): v for k, v in json.load(open(FILE)).items()} if os.path.exists(FILE) else {}


def busy(tic, P, t):
    """True at the times when a signal of the star other than the one of period P is in transit"""
    t = np.asarray(t, float)
    k = np.zeros(t.shape, bool)
    for p, ep, hours in STARS.get(int(tic), {}).get("signals", []):
        if abs(p / P - 1) > 0.004:
            k |= np.abs((t - ep + p / 2) % p - p / 2) < hours / 24
    return k


def scale(tic, sector):
    """NASA's corrected brightness, less one, is to be multiplied by this"""
    q = STARS.get(int(tic), {}).get("shares", {}).get(str(int(sector)))
    return q["nasa"] / q["pixels"] if q else 1.0


def evidence(tic, P, A, B, F, t0, sec, DT=10 / 1440.0):
    """the evidence of the search (sectors, durations, bins) and the light curve, corrected and without the other signals"""
    A, B, F = A.copy(), B.copy(), F.copy()
    for s in range(len(t0)):
        g = scale(tic, sec[s])
        A[s] /= g  # A goes with y / noise², B with 1 / noise²
        B[s] /= g * g
        F[s] *= g
        k = busy(tic, P, t0[s] + np.arange(A.shape[-1]) * DT)
        A[s][..., k] = 0
        B[s][..., k] = 0
        F[s][..., k] = np.nan
    return A, B, F
