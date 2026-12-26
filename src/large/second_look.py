"""A second look at TIC 806647328, with its three signals cut out: what else repeats?

The period is chosen on the sectors that were read, then tested on the others. Light: 10-minute means, 1-day running median, boxes of
three lengths. This is how the signal at 2.337 d was found; the network search had missed it. usage: second_look.py"""

import paths
import numpy as np, numba as nb, pandas as pd, ffi

TIC = 806647328
FOUND = [
    (2.860763, 2229.7839, 1.9),
    (6.827456, 2235.5599, 2.8),
    (5.890941, 2651.1826, 2.2),
]  # days, BTJD, hours
DT = 1 / 144


def curves(tic):
    """(sector, kind, time, light) of every sector, in means of about 10 minutes"""
    s = pd.read_parquet(paths.STARS).set_index("tic").loc[tic]
    k = pd.read_parquet(paths.LIGHT_CURVES).query("tic == @tic")
    out = []
    for sector, kind, r in ffi.light(tic, list(zip(k.sector, k.key)), (float(s.RA_OBJ), float(s.DEC_OBJ))):
        t, f, ok = (r["t"], r["f"], r["ok"]) if kind == "2min" else r
        g = ok & np.isfinite(t) & np.isfinite(f) & (f > 0)
        t, f = t[g], f[g] / np.median(f[g])
        if np.median(np.diff(t)) < 0.0055:
            i = np.floor((t - t[0]) / DT).astype(int)
            n = np.bincount(i)
            h = n > (2 if kind == "2min" else 0)
            t, f = np.bincount(i, t)[h] / n[h], np.bincount(i, f)[h] / n[h]
        out.append((sector, kind, t, f))
    return sorted(out, key=lambda x: x[0])


def flat(t, f):
    """regular grid without the known transits, the slow changes, the flares and the deepest points"""
    k = np.round((t - t[0]) / DT).astype(int)
    n = k[-1] + 1
    y = np.full(n, np.nan)
    y[k] = f
    x = t[0] + np.arange(n) * DT
    for P, e, h in FOUND:
        y[np.abs((x - e + P / 2) % P - P / 2) < (h / 2 + 0.4) / 24] = np.nan
    y = y - pd.Series(y).rolling(145, center=True, min_periods=31).median().values
    s = 1.4826 * np.nanmedian(np.abs(y - np.nanmedian(y)))
    y[(y > 3.5 * s) | (y < -8 * s)] = np.nan
    return x, y


def boxes(y, m):
    """depth over variance, and one over variance, of a box of m bins at every bin"""
    g = np.isfinite(y)
    c = np.convolve(g, np.ones(m), "same")
    d = -np.convolve(np.where(g, y, 0), np.ones(m), "same") / np.maximum(c, 1)
    ok = c >= 0.7 * m
    e = 1.4826 * np.median(np.abs(d[ok] - np.median(d[ok])))
    return np.where(ok, d - np.median(d[ok]), 0) / e**2, np.where(ok, 1 / e**2, 0)


def stack(L, m):
    Q = [(x[0], *boxes(y, m)) for x, y in L if np.isfinite(y).sum() > 300]
    n = np.array([len(q[1]) for q in Q])
    A = np.zeros((len(Q), n.max()))
    B = A.copy()
    for i, q in enumerate(Q):
        A[i, : n[i]], B[i, : n[i]] = q[1:]
    return A, B, np.array([q[0] for q in Q]), n


@nb.njit(parallel=True, cache=True)
def search(A, B, t0, n, P):
    """strongest phase of every period, and its date"""
    R = np.zeros(len(P))
    E = np.zeros(len(P))
    for j in nb.prange(len(P)):
        nbin = int(P[j] * 144)
        a = np.zeros(nbin)
        b = np.zeros(nbin)
        for s in range(len(t0)):
            for i in range(n[s]):
                if B[s, i] > 0:
                    q = int(((t0[s] + i / 144) / P[j]) % 1.0 * nbin)
                    a[q] += A[s, i]
                    b[q] += B[s, i]
        for q in range(nbin):
            if b[q] > 0:
                z = a[q] / np.sqrt(b[q])
                if z > R[j]:
                    R[j] = z
                    E[j] = (q + 0.5) / nbin * P[j]
    return R, E


def at(S, P, e):
    """strength, depth and error in ppm, and number of transits at one period and date"""
    A, B, t0, n = S
    a = b = 0.0
    c = 0
    for s in range(len(t0)):
        k = np.arange(int(np.ceil((t0[s] - e) / P)), int((t0[s] + (n[s] - 1) * DT - e) // P) + 1)
        i = np.round((e + k * P - t0[s]) / DT).astype(int)
        i = i[(i >= 0) & (i < n[s])]
        a += A[s, i].sum()
        b += B[s, i].sum()
        c += (B[s, i] > 0).sum()
    return (a / np.sqrt(b), a / b * 1e6, b**-0.5 * 1e6, c) if b > 0 else (0, 0, 0, 0)


if __name__ == "__main__":
    C = curves(TIC)
    read = [flat(t, f) for s, k, t, f in C if k == "2min"]
    new = [flat(t, f) for s, k, t, f in C if k != "2min"]
    P = 1 / np.arange(1 / 14, 1, 0.3 * 0.08 / 850)
    rng = np.random.default_rng(1)
    print(len(P), "periods from 1 to 14 days")
    for m in (10, 15, 22):
        S, U = stack(read, m), stack(new, m)
        R, E = search(*S, P)
        upside_down = search(-S[0], *S[1:], P)[0].max()
        print(
            f"box of {m / 6:.1f} h; the best period of the light turned upside down has strength {upside_down:.1f}"
        )
        for _ in range(6):
            j = R.argmax()
            p = P[j]
            e = E[j] + np.floor((2600 - E[j]) / p) * p
            R[np.abs(P / p - 1) < 0.004] = 0
            # period and date free within what the read sectors allow
            g = [
                (p + a * m / 144 / (900 / p) / 16, e + b * DT)
                for a in np.arange(-12, 13)
                for b in np.arange(-6, 7)
            ]
            z = np.array([at(S, *q)[0] for q in g])
            best = at(S, *g[z.argmax()])
            g = [q for q, w in zip(g, z) if w > z.max() - 1]
            top = lambda shift: max(at(U, a, b + shift)[0] for a, b in g)
            v = top(0)
            wrong = np.array([top(x) for x in rng.uniform(0.15, p - 0.15, 400)])
            q = max(g, key=lambda q: at(U, *q)[0])
            u = at(U, *q)
            print(
                f"   {p:.4f} d: read {best[0]:.1f}, {best[1]:.0f} ppm; unread {v:.1f}, {u[1]:.0f} +- {u[2]:.0f} ppm, {u[3]} transits; "
                f"wrong phases that do as well {(wrong >= v).mean():.4f}, best {wrong.max():.1f}; {q[0]:.5f} d, BTJD {q[1]:.3f}"
            )
