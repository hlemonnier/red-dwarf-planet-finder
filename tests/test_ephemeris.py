"""The date and the period of a simulated planet come out right, on a star with spots, whatever the length of the exposures."""

import numpy as np
import pytest

import ephemeris, fit

R = M = 0.4  # star, in solar units
P, DATE = 3.7012, 1301.0374  # days


@pytest.mark.parametrize("exposure", [2, 10])
def test_date_and_period(exposure):
    pulls = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        series = []
        for start in (1000, 1027, 1700):
            t = start + np.arange(0, 26, exposure / 1440)
            f = 1 + 0.01 * np.sin(2 * np.pi * t / 4.3) + rng.normal(0, 3e-3 / exposure**0.5, len(t))
            h = (t - DATE + P / 2) % P - P / 2
            f *= 1 + fit.model(h, P, 0.045, 0.3, M, R, exp=exposure / 1440)
            f[rng.integers(0, len(t), 20)] += 0.03  # flares
            series.append((t, f, exposure / 1440))
        m = ephemeris.measure(series, P + 2e-5, DATE + 0.003, 0.08, M, R)
        n = np.round((m["T0"] - DATE) / P)
        assert m["T0_err"] < 1.5 / 1440
        pulls += [(m["T0"] - DATE - n * P) / m["T0_err"], (m["P"] - P) / m["P_err"]]
    assert np.sqrt(np.mean(np.square(pulls))) < 1.8, pulls
