"""Period search for several hundred thousand stars. Same statistic as fold.py (Sum a)^2 / Sum b over the transits, with three changes:
- the trial periods are close enough at long periods too (fold.py left out a factor 1/P);
- a period is skipped only when it cannot reach the threshold: by Cauchy-Schwarz, the evidence of a set of sectors is at most the
  sum of the best evidence of each sector, whatever the phases. This is exact, not an approximation;
- the evidence of one event is capped at 1.3 times the third strongest event of the star (never below 5 sigma), so that one or two
  strong dips cannot carry a period. Those dips go to the list of single events instead."""

import numpy as np, numba as nb

DT = 10 / 1440.0
DUR = np.array([4, 6, 9, 12, 18, 27, 40, 58, 84])  # 40 min to 14 h
STEP = np.array([1, 2, 2, 3, 4, 6, 9, 14, 20])
P0 = 3.0
MID = 2100


def freqs(f0, f1, d0):
    """from f0 to f1 with step d0 * min(1, P0 f)"""
    fb = 1 / P0
    a = (
        f0 * np.exp(np.arange(0, np.log(max(min(fb, f1), f0) / f0) / (d0 * P0) + 1e-9) * d0 * P0)
        if f0 < fb
        else np.empty(0)
    )
    b = np.arange(max(fb, f0), f1, d0)
    return np.concatenate([a, b])


@nb.njit(fastmath=True, cache=True, nogil=True)
def coarse(A, B, fc, w, pos, m, pa, pb):
    """profiles of one sector at every coarse frequency; returns the best a^2/b of each"""
    n = len(A)
    q = n // m
    mid = m * q // 2
    a = np.zeros((m, q + 1), np.float32)
    b = np.zeros((m, q + 1), np.float32)
    for r in range(m):
        for j in range(q + 1):
            i = r + j * m
            if i < n:
                a[r, j] = A[i]
                b[r, j] = B[i]
    N = m * (q + 1)
    u = np.zeros(len(fc), np.float32)
    for k in range(len(fc)):
        Pb = 1 / fc[k] / DT
        sa = pa[pos[k] : pos[k] + w[k]]
        sb = pb[pos[k] : pos[k] + w[k]]
        sa[:] = 0
        sb[:] = 0
        for c in range(int(np.floor(-mid / Pb)) - 1, int(np.ceil((N - mid) / Pb)) + 1):
            base = int(np.floor(c * Pb + mid + 0.5))
            r = base % m
            q0 = (base - r) // m
            j0 = max(0, -q0)
            j1 = min(w[k], q + 1 - q0)
            if j1 <= j0:
                continue
            x = a[r]
            y = b[r]
            for j in range(j0, j1):
                sa[j] += x[q0 + j]
            for j in range(j0, j1):
                sb[j] += y[q0 + j]
        best = np.float32(0)
        for j in range(w[k]):
            v = max(sa[j], np.float32(0))
            best = max(best, v * v / (sb[j] + np.float32(1e-6)))
        u[k] = best
    return u


@nb.njit(fastmath=True, nogil=True, cache=True)
def add(sa, sb, pa, pb, o, sh, nph, w):
    """sa[j] += profile[(j+sh) mod nph], j < w"""
    e = min(nph - sh, w)
    x = pa[o + sh : o + sh + e]
    y = pb[o + sh : o + sh + e]
    for j in range(e):
        sa[j] += x[j]
    for j in range(e):
        sb[j] += y[j]
    r = w - e
    x = pa[o : o + r]
    y = pb[o : o + r]
    for j in range(r):
        sa[e + j] += x[j]
    for j in range(r):
        sb[e + j] += y[j]


@nb.njit(fastmath=True, cache=True, nogil=True)
def scan(A, B, t0, f, fc, edge, grp, nsub, m, wx, thr):
    """f: fine frequencies, sorted. fc: coarse ones. edge[k]: first fine index of coarse bin k. grp[s]: group of sector s, 0..G-1 in time order.
    returns S, epoch, noise factor for the fine frequencies that can reach thr"""
    ns = A.shape[0]
    nc = len(fc)
    w = np.zeros(nc, np.int64)
    pos = np.zeros(nc + 1, np.int64)
    for k in range(nc):
        lo = f[edge[k]] if edge[k] < edge[k + 1] else fc[k]
        w[k] = int(np.ceil(1 / min(lo, fc[k]) / DT / m)) + 4
        pos[k + 1] = pos[k] + w[k]
    pa = np.zeros((ns, pos[nc]), np.float32)
    pb = np.zeros((ns, pos[nc]), np.float32)
    U = np.zeros(nc)
    for s in range(ns):
        U += coarse(A[s], B[s], fc, w, pos, m, pa[s], pb[s])
    thr2 = thr * thr
    tr = t0.min()
    mid = m * (A.shape[1] // m) // 2 * DT
    G = grp.max() + 1
    ref = np.zeros(G)
    for g in range(G):
        for s in range(ns):
            if grp[s] == g:
                ref[g] = t0[s] + mid
                break
    W = w.max() + 4
    ga = np.zeros((G, W), np.float32)
    gb = np.zeros((G, W), np.float32)
    sa = np.zeros(W, np.float32)
    sb = np.zeros(W, np.float32)
    out = np.zeros((len(f), 3), np.float32)
    nev = 0
    for k in range(nc):
        if U[k] < thr2 or edge[k] == edge[k + 1]:
            continue
        i0, i1 = edge[k], edge[k + 1]
        n1 = min(nsub, i1 - i0) if G < ns else 1
        for c in range(n1):
            a0 = i0 + (i1 - i0) * c // n1
            a1 = i0 + (i1 - i0) * (c + 1) // n1
            if G < ns:
                P = 1 / (0.5 * (f[a0] + f[a1 - 1]))
                nph = int(np.ceil(P / DT / m))
                wg = min(int(np.ceil(1 / f[a0] / DT / m)) + 2, nph + 2)
                u = 0.0
                for g in range(G):
                    ga[g, :wg] = 0
                    gb[g, :wg] = 0
                    for s in range(ns):
                        if grp[s] != g:
                            continue
                        x = ((ref[g] - t0[s] - mid) / P) % 1.0
                        sh = int(np.floor(x * P / DT / m + 0.5))
                        if sh >= nph:
                            sh = 0
                        add(ga[g], gb[g], pa[s], pb[s], pos[k], sh, nph, wg)
                    b = np.float32(0)
                    for j in range(wg):
                        v = max(ga[g, j], np.float32(0))
                        b = max(b, v * v / (gb[g, j] + np.float32(1e-6)))
                    u += b
                if u < thr2:
                    continue
            for i in range(a0, a1):
                P = 1 / f[i]
                nph = int(np.ceil(P / DT / m))
                sa[:nph] = 0
                sb[:nph] = 0
                for g in range(G):
                    x = ((tr - ref[g]) / P) % 1.0
                    sh = int(np.floor(x * P / DT / m + 0.5))
                    if sh >= nph:
                        sh = 0
                    if G < ns:
                        add(sa, sb, ga[g], gb[g], 0, sh, nph, nph)
                    else:
                        add(sa, sb, pa[g], pb[g], pos[k], sh, nph, nph)
                nev += 1
                best = np.float32(0)
                for j in range(nph):
                    v = max(sa[j], np.float32(0))
                    v = v * v / (sb[j] + np.float32(1e-6))
                    sb[j] = v
                    best = max(best, v)
                if best < thr2:
                    continue
                bj = 0
                for j in range(nph):
                    if sb[j] == best:
                        bj = j
                        break
                rm = 1.0
                if nph > 2 * wx + 12:
                    tot = 0.0
                    n = 0
                    for j in range(nph):
                        g_ = abs(j - bj)
                        g_ = min(g_, nph - g_)
                        if g_ > wx and sb[j] > 0:
                            tot += sb[j]
                            n += 1
                    rm = max(1.0, tot / (n + 6))
                out[i, 0] = np.sqrt(best / rm)
                out[i, 1] = bj * m * DT
                out[i, 2] = np.sqrt(rm)
    return out, nev


def tmax(P, M, R):
    return P / np.pi * np.arcsin(np.minimum(1, R * 0.00465047 / ((M * (P / 365.25) ** 2) ** (1 / 3))))


def groups(t0, span=125.0):
    """sectors close in time belong together"""
    g = np.zeros(len(t0), np.int64)
    s = t0[0]
    k = 0
    for i in range(1, len(t0)):
        if t0[i] - s > span - 29:
            k += 1
            s = t0[i]
        g[i] = k
    return g


def search(A, B, t0, M, R, pmin=0.5, pmax=30.0, osf=3.0, thr=6.0):
    pmax = min(pmax, (t0.max() - t0.min() + 28.5) / 2)  # three transits at least
    """A,B (sector, duration, bin), sectors in time order"""
    n = A.shape[2]
    T = max(t0.max() - t0.min() + n * DT, 20)
    g = groups(t0)
    L = max(t0[g == k].max() - t0[g == k].min() for k in range(g.max() + 1)) + 29.2
    if g.max() + 1 > 0.7 * len(t0):
        g = np.arange(len(t0))
    res = []
    for d in range(len(DUR)):
        D = DUR[d] * DT
        f = freqs(1 / pmax, 1 / pmin, D / (osf * T))
        tm = tmax(1 / f, M, R)
        ok = (D <= 1.4 * tm + DT) & (D >= 0.5 * tm)
        if ok.sum() < 2:
            continue
        i = np.where(ok)[0]
        f = f[i[0] : i[-1] + 1]
        fc = freqs(f[0], f[-1] + 1e-9, D / (4 * n * DT))
        e = np.concatenate([[0], np.searchsorted(f, (fc[1:] + fc[:-1]) / 2), [len(f)]])
        o, nev = scan(
            np.ascontiguousarray(A[:, d]),
            np.ascontiguousarray(B[:, d]),
            t0,
            f,
            fc,
            e,
            g,
            max(1, int(np.ceil(L / 29.2))),
            int(STEP[d]),
            int(np.ceil(1.5 * DUR[d] / STEP[d])),
            thr,
        )
        res.append((d, f, o, nev))
    return res


@nb.njit(cache=True, nogil=True)
def exact(A, B, t0, P, ep):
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


def singles(A, B, k=3):
    """the k strongest separate events of each sector: (sector index, bin, duration index, z, depth)"""
    z = A / np.sqrt(B + 1e-6) * (B > 0)
    out = []
    for s in range(len(A)):
        m = z[s].max(0)
        for _ in range(k):
            i = int(m.argmax())
            if m[i] <= 0:
                break
            d = int(z[s, :, i].argmax())
            out.append((s, i, d, float(m[i]), float(A[s, d, i] / B[s, d, i])))
            h = int(0.9 * DUR[d]) + 6
            m[max(0, i - h) : i + h + 1] = 0
    return out


def cap(A, B, ev, floor=5.0):
    z = sorted((e[3] for e in ev), reverse=True)
    zc = max(floor, 1.3 * z[2]) if len(z) > 2 else floor
    if len(z) and z[0] > zc:
        A = np.minimum(A, np.float32(zc) * np.sqrt(B))
    return A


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


def peaks(res, A, B, t0, k=5):
    """rows S, P, epoch (after the first sector starts), duration index, depth, transits, share of the largest transit, noise factor, S without the largest, chi2"""
    T = max(t0.max() - t0.min() + A.shape[2] * DT, 20)
    c = []
    for d, f, o, _ in res:
        s = o[:, 0].copy()
        for _ in range(k * 2):
            i = int(s.argmax())
            if s[i] <= 0:
                break
            c.append((s[i], 1 / f[i], o[i, 1], d, o[i, 2]))
            s[np.searchsorted(f, f[i] * 0.997) : np.searchsorted(f, f[i] * 1.003) + 1] = 0
    c.sort(reverse=True)
    out = []
    for S, P, e, d, rm in c:
        if any(abs(P / x[1] - 1) < 0.003 for x in out):
            continue
        r = refine(A, B, t0, P, e, d, T)
        if len(r) < 2:
            continue
        e = events(A, B, t0, int(r[3]), r[1], r[2])
        if len(e) < 3:
            continue
        i = e[:, 3].argmax()
        if not e[i, 3] < 0.7 * e[:, 3].sum():
            continue
        a, b = e[:, 3].sum() - e[i, 3], e[:, 4].sum() - e[i, 4]
        x = e[:, 3].sum() / e[:, 4].sum()
        ch = ((e[:, 3] - x * e[:, 4]) ** 2 / e[:, 4]).sum() / (len(e) - 1)
        out.append((r[0] / rm,) + r[1:] + (rm, a / np.sqrt(b) / rm if b > 0 else 0, ch))
        if len(out) >= k:
            break
    return np.array(sorted(out, reverse=True), float).reshape(-1, 10)


def find(A, B, t0, M, R, k=5, thr=6.0, **kw):
    """A, B already cleaned. t0 sorted. returns the peaks and the single events"""
    ev = singles(A, B)
    C = cap(A, B, ev)
    res = search(C, B, t0, M, R, thr=thr, **kw)
    return peaks(res, C, B, t0, k), ev, sum(r[3] for r in res)
