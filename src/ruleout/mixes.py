"""Check 2: the signals on stars that have another one, posted by others or found here, with the transits of the other signals masked."""

import paths  # noqa: F401, sets the import path
import timing, numpy as np, pandas as pd, fold, crowded, stars

DT = fold.DT


def net(t, d):
    z = np.load(f"{timing.H}out/ab_{t}.npz")
    g = np.array([crowded.scale(t, s) for s in z["sec"]])[:, None]
    return z["A"][:, d] / g, z["B"][:, d] / g**2, z["t0"]


def best(t, d, P0, dP, mask=None):
    A, B, t0 = net(t, d)
    if mask is not None:
        A, B = mask(A, B, t0)
    b = (-9,)
    for P in np.linspace(P0 - dP, P0 + dP, 401):
        for e in np.arange(0, P, 2 * DT):
            a, q, n, _ = fold.exact(A, B, t0, P, e)
            if q > 0 and a / np.sqrt(q) > b[0]:
                b = (a / np.sqrt(q), P, e + t0.min(), a / q * 1e6, n)
    return b


def masker(P, ep, w):
    def f(A, B, t0):
        A, B = A.copy(), B.copy()
        for s in range(len(t0)):
            t = t0[s] + np.arange(A.shape[1]) * DT
            k = np.abs((t - ep + P / 2) % P - P / 2) < w
            A[s][k] = 0
            B[s][k] = 0
        return A, B

    return f


def at(t, d, P, ep, mask=None):
    A, B, t0 = net(t, d)
    A, B = mask(A, B, t0) if mask else (A, B)
    a, q, n, _ = fold.exact(A, B, t0, P, (ep - t0.min()) % P)
    return a / np.sqrt(q), a / q * 1e6, n, q


def known():
    """the other signals of each star, refined on our data: period, date, half width to mask"""
    if stars.LARGE:  # a candidate posted by the RAVEN team, and the four signals of the twin stars
        a = best(408248459, 4, 3.293665, 0.004)
        L = {408248459: [(a[1], a[2], 0.09)]}
        return L | {t: [(p, ep, h / 24) for p, ep, h in q["signals"]] for t, q in crowded.STARS.items()}
    a = best(92350382, 2, 2.90371, 0.0002)
    b = best(92350382, 3, 7.36665, 0.0005)
    c = best(96202086, 0, 0.630483, 0.00002)
    return {92350382: [(a[1], a[2], 0.09), (b[1], b[2], 0.11)], 96202086: [(c[1], c[2], 0.03)]}


def pairs():
    """every new signal that shares its star, with the signals to mask"""
    L = known()
    for _, x in timing.s[timing.s.kind.isin([paths.NEW, "listed"]) & timing.s.tic.isin(L)].iterrows():
        yield x, [q for q in L[x.tic] if abs(q[0] / x.P - 1) > 0.004]


def table():
    o = []
    for x, L in pairs():

        def mask(A, B, t0):
            for P, ep, w in L:
                A, B = masker(P, ep, w)(A, B, t0)
            return A, B

        S, _, n, q = at(x.tic, x.d, x.P, x.ep)
        S1, dep, n1, q1 = at(x.tic, x.d, x.P, x.ep, mask)
        want = S * np.sqrt(q1 / q)
        o.append(
            dict(
                tic=x.tic,
                P=x.P,
                S=S,
                transits=n,
                S_masked=S1,
                transits_left=n1,
                S_expected=want,
                fail=n1 < 3 or S1 < 0.75 * want,
            )
        )
    return pd.DataFrame(o)


if __name__ == "__main__":
    o = table()
    o.to_parquet(timing.H + "out/mixes.parquet")
    print(o.round(2).to_string())
