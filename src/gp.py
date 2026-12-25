"""Classical yardstick 2: the best published approach for active stars (nuance, Garcia et al. 2024): fit a Gaussian process
to the star's variability and compute the likelihood of a transit at every time jointly with it, without detrending.
Exact O(N) algebra (celerite, Foreman-Mackey et al. 2017). Kernel: granulation term + rotation (period and half period)."""

import numpy as np, numba as nb
from scipy.optimize import minimize

DUR = np.array([4, 6, 9, 12, 18, 27])
DT = 10 / 1440.0


def sho(S, w, Q):  # variance form: S = variance of the term
    r = np.sqrt(4 * Q * Q - 1)
    return S, S / r, w / (2 * Q), w / (2 * Q) * r


def coefs(p):
    ljit, lsg, lwg, lsr, lP, lQ, f = p
    P = np.exp(lP)
    Q = 0.6 + np.exp(lQ)
    s = np.exp(2 * lsr)
    g = 1 / (1 + np.exp(-f))
    T = [
        sho(np.exp(2 * lsg), np.exp(lwg), 0.7072),
        sho(s * g, 2 * np.pi / P * 1.0, Q + 0.5),
        sho(s * (1 - g), 4 * np.pi / P, Q),
    ]
    return np.array(T).T, np.exp(2 * ljit)


@nb.njit(cache=True, fastmath=True, nogil=True)
def factor(t, dg, a, b, c, d, y):
    """returns D, W, phi products and the log-likelihood; W is (N,2J)"""
    N = len(t)
    J = len(a)
    J2 = 2 * J
    S = np.zeros((J2, J2))
    W = np.zeros((N, J2))
    D = np.zeros(N)
    ph = np.zeros((N, J2))
    U = np.zeros((N, J2))
    z = np.zeros(N)
    f = np.zeros(J2)
    sa = a.sum()
    ll = 0.0
    v = np.zeros(J2)
    sw = np.zeros(J2)
    for n in range(N):
        if n > 0:
            dt = t[n] - t[n - 1]
            for j in range(J):
                e = np.exp(-c[j] * dt)
                ph[n, 2 * j] = e
                ph[n, 2 * j + 1] = e
            for j in range(J2):
                f[j] = ph[n, j] * (f[j] + W[n - 1, j] * z[n - 1])
                for k in range(j + 1):
                    S[j, k] = ph[n, j] * ph[n, k] * (S[j, k] + D[n - 1] * W[n - 1, j] * W[n - 1, k])
                    S[k, j] = S[j, k]
        for j in range(J):
            C = np.cos(d[j] * t[n])
            s = np.sin(d[j] * t[n])
            U[n, 2 * j] = a[j] * C + b[j] * s
            U[n, 2 * j + 1] = a[j] * s - b[j] * C
            v[2 * j] = C
            v[2 * j + 1] = s
        q = dg[n] + sa
        zz = y[n]
        for j in range(J2):
            x = 0.0
            for k in range(J2):
                x += S[j, k] * U[n, k]
            sw[j] = x
            q -= U[n, j] * x
            zz -= U[n, j] * f[j]
        if q <= 0:
            return D, W, ph, U, z, -1e30
        D[n] = q
        z[n] = zz
        ll -= 0.5 * (np.log(q) + zz * zz / q)
        for j in range(J2):
            W[n, j] = (v[j] - sw[j]) / q
    return D, W, ph, U, z, ll


@nb.njit(cache=True, fastmath=True, nogil=True)
def linear(idx, D, W, ph, U, z, n, dur, tail=400):
    """a,b for every centre: T'K^-1 y and T'K^-1 T, T a box; idx = grid bin of each data point"""
    N = len(D)
    J2 = W.shape[1]
    A = np.zeros((len(dur), n), np.float32)
    B = np.zeros((len(dur), n), np.float32)
    f = np.zeros(J2)
    first = np.searchsorted(idx, np.arange(n + 1))
    for k in range(len(dur)):
        w = dur[k]
        l = w // 2
        for i in range(n):
            i0 = first[max(0, i - l)]
            i1 = first[min(n, i + w - l)]
            if i1 - i0 < 0.4 * w:
                continue
            f[:] = 0
            aa = 0.0
            bb = 0.0
            u = 0.0
            for m in range(i0, min(N, i1 + tail)):
                if m > i0:
                    for j in range(J2):
                        f[j] = ph[m, j] * (f[j] + W[m - 1, j] * u)
                u = 1.0 if m < i1 else 0.0
                for j in range(J2):
                    u -= U[m, j] * f[j]
                aa += u * z[m] / D[m]
                bb += u * u / D[m]
                if m >= i1 + 30 and abs(u) < 1e-3:
                    break
            A[k, i] = -aa
            B[k, i] = bb
    return A, B


def runmed(z, w=145):
    import pandas as pd

    return pd.Series(z).rolling(w, center=True, min_periods=10).median().values


def noise(f):
    d = f[2:] - 2 * f[1:-1] + f[:-2]
    return max(1.4826 * np.nanmedian(np.abs(d)) / np.sqrt(6), 1e-6)


def fit(f, maxiter=40):
    """f: flux of one sector on the grid (NaN = no data). returns a,b in physical units and the parameters"""
    s = noise(f)
    z = f / s
    r = z - runmed(z, 73)
    sd = max(1.0, 1.4826 * np.nanmedian(np.abs(r)))
    ok = np.isfinite(z) & ~(r > 4 * sd) & ~(np.abs(r) > 60 * sd)
    idx = np.where(ok)[0]
    y = z[ok]
    y = y - np.median(y)
    t = idx * DT
    # starting period: autocorrelation
    g = np.zeros(8400)
    g[idx] = np.clip(y, *np.percentile(y, [1, 99]))
    g[idx] -= g[idx].mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(g)) ** 2)[:1800]
    mk = np.zeros(8400)
    mk[idx] = 1
    am = np.fft.irfft(np.abs(np.fft.rfft(mk)) ** 2)[:1800]
    ac = ac / np.maximum(am, 50)
    ac = np.convolve(ac / ac[0], np.ones(3) / 3, "same")
    pk = [i for i in range(12, 1799) if ac[i] >= ac[i - 1] and ac[i] > ac[i + 1] and ac[i] > 0.05]
    P0 = (max(pk, key=lambda i: ac[i]) * DT) if pk else 5.0
    sv = max(np.std(y), 1.0)
    st = slice(None)
    lo = np.array([-1.0, -4, -3, -4, np.log(0.08), -2, -3])
    hi = np.array([4.0, 8, 5, 9, np.log(30), 6, 3.0])
    yy = np.clip(y, -1e4, 1e4)

    def fun(p):
        q = np.clip(p, lo, hi)
        (a, b, c, d), j = coefs(q)
        ll = factor(t, np.full(len(t), j), a, b, c, d, yy)[5]
        return -ll / len(t) * 10 + 0.5 * ((p - q) ** 2).sum() + 1e-3 * ((q - (lo + hi) / 2) ** 2).sum()

    best = None
    for lsr, lq in ((np.log(sv * 0.9), 2.0), (np.log(sv * 0.2), 0.0)):
        p0 = np.clip(np.array([0.0, np.log(sv * 0.3), 1.0, lsr, np.log(P0), lq, 0.0]), lo, hi)
        o = minimize(
            fun, p0, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=maxiter, maxfun=400)
        )
        if best is None or o.fun < best.fun:
            best = o
    p = np.clip(best.x, lo, hi)
    (a, b, c, d), j = coefs(p)
    D, W, ph, U, zz, ll = factor(t, np.full(len(t), j), a, b, c, d, yy)
    A, B = linear(idx, D, W, ph, U, zz, len(f), DUR)
    return A / s, B / s**2, p
