"""Rules shared by the search around Sun-like stars: the durations, the mass of a star, and where the evidence counts."""

import numpy as np, fold2


def clean(A, B, F0):
    """no evidence where fewer than 40% of the data in the window exist"""
    ok = np.isfinite(F0).astype(np.float32)
    c = np.concatenate([np.zeros((len(F0), 1), np.float32), ok.cumsum(1)], 1)
    n = F0.shape[1]
    i = np.arange(n)
    A, B = A.copy(), B.copy()
    for d, w in enumerate(fold2.DUR):
        k = (c[:, np.minimum(i + w - w // 2, n)] - c[:, np.maximum(i - w // 2, 0)]) < 0.4 * w
        A[:, d][k] = 0
        B[:, d][k] = 0
    return np.nan_to_num(A).astype(np.float32), np.nan_to_num(B).astype(np.float32)


def mass(radius, teff, logg):
    """in solar masses, from the temperature, or from the gravity when it gives a plausible value"""
    if teff < 3950:
        return float(np.clip(radius, 0.09, 0.65))  # rule of the red-dwarf search
    m = np.interp(
        teff,
        [3900, 4400, 5000, 5500, 5772, 6000, 6500, 7000, 7600],
        [0.6, 0.7, 0.82, 0.95, 1.0, 1.1, 1.3, 1.5, 1.75],
    )
    if np.isfinite(logg):
        q = 10 ** (logg - 4.438) * radius**2
        if 0.4 < q < 2.5:
            m = q
    return float(m)


def blank(A, B, t0, period, date, d):
    """removes the evidence at the dates of one signal"""
    w = max(0.75 * fold2.DUR[d] * fold2.DT, 1 / 24)
    for s in range(len(t0)):
        t = t0[s] + np.arange(A.shape[2]) * fold2.DT
        k = np.abs((t - date + period / 2) % period - period / 2) < w
        A[s][:, k] = 0
        B[s][:, k] = 0
