"""Periodic search shared by every method.

A method (network, matched filter, Gaussian process) gives, for each time t and duration D, the coefficients of the
log-likelihood of a transit of depth x centred there: L(x) = A x - B x^2 / 2. Over the transits of one planet A and B
add up, the best depth is A/B and the signal-to-noise is A/sqrt(B).

The scan folds each sector once on a coarse period grid (the grid one sector can resolve), then, for every period of the
fine grid that the whole baseline resolves, adds the sector profiles with the right phase shift. The best peaks are then
recomputed exactly."""

import numpy as np, numba as nb

DT = 10 / 1440.0
DUR = np.array([4, 6, 9, 12, 18, 27])  # durations in 10-minute bins: 40 min, 1 h, 1.5 h, 2 h, 3 h, 4.5 h
STEP = np.array([1, 1, 2, 3, 4, 6])  # epoch step for each duration, in bins


@nb.njit(fastmath=True, cache=True, nogil=True)
def _coarse(a, b, fc, m, dfc):
    """a,b: (m,q+1) interleaved series of one sector. Profiles referenced to the sector centre."""
    n = a.shape[1] - 1
    mid = a.shape[0] * n // 2
    nf = len(fc)
    pos = np.zeros(nf + 1, np.int64)
    for k in range(nf):
        pos[k + 1] = (
            pos[k] + int(np.ceil(1 / max(fc[k] - 0.51 * dfc, fc[0] * (1 - 1e-9)) / DT / m)) + 3
        )  # wide enough for every period that will use this profile
    pa = np.zeros(pos[-1], np.float32)
    pb = np.zeros(pos[-1], np.float32)
    N = a.shape[0] * (n + 1)
    for k in range(nf):
        Pb = 1 / fc[k] / DT
        w = pos[k + 1] - pos[k]
        sa = pa[pos[k] : pos[k + 1]]
        sb = pb[pos[k] : pos[k + 1]]
        for c in range(int(np.floor(-mid / Pb)) - 1, int(np.ceil((N - mid) / Pb)) + 1):
            base = int(np.floor(c * Pb + mid + 0.5))
            r = base % m
            q0 = (base - r) // m
            j0 = max(0, -q0)
            j1 = min(w, n + 1 - q0)
            if j1 <= j0:
                continue
            x = a[r]
            y = b[r]
            for j in range(j0, j1):
                sa[j] += x[q0 + j]
            for j in range(j0, j1):
                sb[j] += y[q0 + j]
    return pos, pa, pb


@nb.njit(fastmath=True, cache=True, nogil=True)
def _scan(A, B, t0, fr, m, dfc, wx):
    ns, n = A.shape
    q = n // m
    f0 = fr.min()
    nc = int((fr.max() - f0) / dfc) + 2
    fc = f0 + np.arange(nc) * dfc
    tr = t0.min()
    L = []
    for s in range(ns):
        a = np.zeros((m, q + 1), np.float32)
        b = np.zeros((m, q + 1), np.float32)
        for r in range(m):
            for j in range(q + 1):
                i = r + j * m
                if i < n:
                    a[r, j] = A[s, i]
                    b[r, j] = B[s, i]
        L.append(_coarse(a, b, fc, m, dfc))
    mid = m * q // 2
    nf = len(fr)
    out = np.zeros((nf, 3), np.float32)
    mx = int(1 / f0 / DT / m) + 4
    sa = np.empty(mx, np.float32)
    sb = np.empty(mx, np.float32)
    for k in range(nf):
        P = 1 / fr[k]
        nph = int(np.ceil(P / DT / m))
        kc = int((fr[k] - f0) / dfc + 0.5)
        sa[:nph] = 0
        sb[:nph] = 0
        for s in range(ns):
            pos, pa, pb = L[s]
            o = pos[kc]
            u = ((tr - t0[s] - mid * DT) / P) % 1.0
            sh = int(np.floor(u * P / DT / m + 0.5))  # epoch j=0 sits sh steps after the sector centre
            if sh >= nph:
                sh = 0
            e = nph - sh
            x = pa[o + sh : o + sh + e]
            y = pb[o + sh : o + sh + e]
            for j in range(e):
                sa[j] += x[j]
            for j in range(e):
                sb[j] += y[j]
            x = pa[o : o + sh]
            y = pb[o : o + sh]
            for j in range(sh):
                sa[e + j] += x[j]
            for j in range(sh):
                sb[e + j] += y[j]
        best = np.float32(0)
        tot = np.float32(0)
        for j in range(nph):
            v = sa[j]
            v2 = v * v / (sb[j] + np.float32(1e-6))
            v2 = v2 if v > 0 else np.float32(0)
            sb[j] = v2
            best = max(best, v2)
        bj = 0
        for j in range(nph):
            if sb[j] == best:
                bj = j
                break
        rm = np.float32(1)
        if nph > 2 * wx + 12:  # noise of the statistic at the same period, away from the peak
            c = 0  # positive side only: a method may push the statistic down next to a transit
            for j in range(nph):
                g = abs(j - bj)
                g = min(g, nph - g)
                if g > wx and sb[j] > 0:
                    tot += sb[j]
                    c += 1
            rm = max(np.float32(1), tot / np.float32(c + 6))
        out[k, 0] = np.sqrt(best / rm)
        out[k, 1] = bj * m * DT
        out[k, 2] = np.sqrt(rm)
    return out


def tmax(P, M, R):
    return (
        P / np.pi * np.arcsin(np.minimum(1, R * 0.00465047 / ((M * (P / 365.25) ** 2) ** (1 / 3))))
    )  # longest transit, days


def search(A, B, t0, M, R, pmin=0.5, pmax=30.0, osf=3.0):
    """A,B (nsec,ndur,nbin). Periodogram for every duration: list of (duration index, frequencies, [S,epoch])."""
    n = A.shape[2]
    T = max(t0.max() - t0.min() + n * DT, 20)
    res = []
    for d in range(len(DUR)):
        D = DUR[d] * DT
        f = np.arange(1 / pmax, 1 / pmin, D / (osf * T))
        tm = tmax(1 / f, M, R)
        f = f[(D <= 1.4 * tm + DT) & (D >= 0.3 * tm)]
        if len(f) < 2:
            continue
        res.append(
            (
                d,
                f,
                _scan(
                    np.ascontiguousarray(A[:, d]),
                    np.ascontiguousarray(B[:, d]),
                    t0,
                    f,
                    int(STEP[d]),
                    D / (4 * n * DT),
                    int(np.ceil(1.5 * DUR[d] / STEP[d])),
                ),
            )
        )
    return res


@nb.njit(cache=True, nogil=True)
def exact(A, B, t0, P, ep):
    """sum over transits, with linear interpolation in time. A,B (nsec,nbin); epoch in days after t0.min()"""
    a = 0.0
    b = 0.0
    nt = 0
    mx = 0.0
    tr = t0.min()
    n = A.shape[1]
    for s in range(len(t0)):
        off = t0[s] - tr
        for c in range(int(np.ceil((off - ep) / P)), int(np.floor((off + (n - 1) * DT - ep) / P)) + 1):
            x = (ep + c * P - off) / DT
            i = int(x)
            w = x - i
            if i + 1 >= n:
                continue
            y = (1 - w) * B[s, i] + w * B[s, i + 1]
            if y > 0:
                z = (1 - w) * A[s, i] + w * A[s, i + 1]
                a += z
                b += y
                nt += 1
                mx = max(mx, z)
    return a, b, nt, mx


def refine(A, B, t0, P, ep, d, T):
    best = (0,)
    for d2 in range(max(0, d - 1), min(len(DUR), d + 2)):
        D = DUR[d2] * DT
        dp = D * P / T / 6
        for p in P + dp * np.arange(-6, 7):
            for e in ep + D / 8 * np.arange(-6, 7):
                a, b, nt, mx = exact(A[:, d2], B[:, d2], t0, p, e % p)
                if b > 0 and a > 0 and a / np.sqrt(b) > best[0]:
                    best = (a / np.sqrt(b), p, e % p, d2, a / b, nt, mx / a)
    return best


def peaks(res, A, B, t0, k=5):
    """the k best distinct peaks, recomputed exactly: rows S, P, epoch, duration index, depth, transits, share of the largest transit, noise factor. S is divided by the scatter
    of the statistic at the other phases of the same period when that scatter is above 1 (spots, pulsations)"""
    T = max(t0.max() - t0.min() + A.shape[2] * DT, 20)
    c = []
    for d, f, o in res:
        s = o[:, 0].copy()
        for _ in range(k * 2):
            i = int(s.argmax())
            if s[i] <= 0:
                break
            c.append((s[i], 1 / f[i], o[i, 1], d, o[i, 2]))
            s[np.abs(f / f[i] - 1) < 0.003] = 0
    c.sort(reverse=True)
    out = []
    for S, P, e, d, rm in c:
        if any(abs(P / x[1] - 1) < 0.003 for x in out):
            continue
        r = refine(A, B, t0, P, e, d, T)
        if len(r) > 1:
            out.append((r[0] / rm,) + r[1:] + (rm,))
        if len(out) >= k:
            break
    return np.array(sorted(out, reverse=True), float).reshape(-1, 8)


def events(A, B, t0, d, P, ep):
    tr = t0.min()
    ev = []
    n = A.shape[2]
    for s in range(len(t0)):
        off = t0[s] - tr
        for c in range(int(np.floor((off - ep) / P)), int(np.ceil((off + n * DT - ep) / P)) + 1):
            i = int(round((ep + c * P - off) / DT))
            if 0 <= i < n and B[s, d, i] > 0:
                ev.append((s, c, i, A[s, d, i], B[s, d, i]))
    return np.array(ev, float).reshape(-1, 5)
