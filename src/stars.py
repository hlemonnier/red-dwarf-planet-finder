"""The two searches: red dwarfs, or Sun-like stars when the environment variable SEARCH is "large". Lists of stars, and their masses."""

import os

import numpy as np

LARGE = os.environ.get("SEARCH") == "large"
FOLDER = "data/large/" if LARGE else "data/"
TARGETS = FOLDER + "targets.parquet"  # one row per star
TODO = FOLDER + "todo.parquet"  # one row per light curve that the search read

DURATIONS = np.array([4, 6, 9, 12, 18, 27, 40, 58, 84])  # in 10-minute bins: 40 minutes to 14 hours
STEPS = np.array([1, 1, 2, 3, 4, 6, 9, 13, 19])


def mass(s):
    """mass in Suns of a star of the TESS catalogue"""
    R = float(s.RADIUS)
    if not LARGE or s.TEFF < 3950:
        return float(np.clip(R, 0.09, 0.65))
    from_gravity = 10 ** (s.LOGG - 4.438) * R * R
    if 0.4 < from_gravity < 2.5:
        return float(from_gravity)
    T = [3900, 4400, 5000, 5500, 5772, 6000, 6500, 7000, 7600]
    return float(np.interp(s.TEFF, T, [0.6, 0.7, 0.82, 0.95, 1.0, 1.1, 1.3, 1.5, 1.75]))
