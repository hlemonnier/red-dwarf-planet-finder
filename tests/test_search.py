"""A simulated planet in simulated light curves is found again, by the network and by both classical methods."""

import pathlib
import numpy as np
import pytest

import pipeline as pl

MODEL = pathlib.Path(__file__).parents[1] / "data" / "models" / "final_0.pt"
R = M = 0.4  # star, in solar units
P, EPOCH, RADIUS = 3.7, 1.3, 2.5  # days, days, Earth radii


@pytest.fixture(scope="module")
def star():
    """three sectors of a star with 2% spots turning in 4.3 days and 0.1% noise"""
    rng = np.random.default_rng(3)
    t0 = np.array([1000.0, 1027.0, 1700.0])
    t = t0[:, None] + np.arange(4200) / 144
    f = (
        0.01 * np.sin(2 * np.pi * t / 4.3)
        + 0.003 * np.sin(4 * np.pi * t / 4.3 + 1)
        + rng.normal(0, 1e-3, t.shape)
    )
    f[:, 1900:2050] = np.nan  # the gap in the middle of a sector
    F = np.stack([f, f - 1e-3, f + 1e-3], 1).astype(np.float32)
    X = np.zeros((3, 5, 4200), np.float32)
    X[:, 4] = np.isfinite(f)
    G, _ = pl.planet(F, t0, P, EPOCH, RADIUS, 0.2, M, R)
    return F, G.astype(np.float32), X, t0


METHODS = {
    "net": lambda F, X: pl.ab_net(pl.load_net(MODEL), F, X),
    "med": lambda F, X: pl.ab_med(F),
    "gp": lambda F, X: pl.ab_gp(F),
}


@pytest.mark.parametrize("method", METHODS)
def test_planet_is_found(star, method):
    _, G, X, t0 = star
    peaks, _ = pl.find(*METHODS[method](G, X), G, t0, M, R)
    score, period, epoch = peaks[0][:3]
    assert abs(period / P - 1) < 1e-3
    assert abs((epoch - EPOCH + P / 2) % P - P / 2) < 0.04
    assert score > 10


# score that 1% of the real light curves without a planet exceed, for each method (docs/final_test_posthoc.log)
THRESHOLD = {"net": 7.10, "gp": 8.50, "med": 12.05}


@pytest.mark.parametrize("method", METHODS)
def test_nothing_without_a_planet(star, method):
    F, _, X, t0 = star
    peaks, _ = pl.find(*METHODS[method](F, X), F, t0, M, R)
    assert not len(peaks) or peaks[0][0] < THRESHOLD[method]
