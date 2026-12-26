"""Period and date of a signal, measured on the light curves at their exact times, without the network and without 10-minute bins.

Every transit is compared with a planet model of free duration and depth on top of a parabola of its own. The error is the larger of
two: the width of the likelihood, with the noise measured on the scale of the transit, and the scatter when the transits are drawn again."""

import concurrent.futures as cf
import io

import numba as nb, numpy as np, pandas as pd, requests
from astropy.io import fits

import crowded, fit, stars

BUCKET = "https://stpubdata.s3.us-east-1.amazonaws.com/"
MIN = 1 / 1440
STEP = 0.2 * MIN  # of the tabulated model


def two_minute(tic, P=None):
    """NASA's 2-minute light curves of the sectors that the search read: time, brightness and exposure of each.
    With P, the transits of the other signals of the star are left out."""
    d = pd.read_parquet(stars.TODO).query("tic == @tic").sort_values("sector")

    def one(sector, key):
        r = requests.get(BUCKET + key, timeout=120)
        r.raise_for_status()
        x = fits.open(io.BytesIO(r.content), memmap=False)[1].data
        ok = (x["QUALITY"] == 0) & np.isfinite(x["PDCSAP_FLUX"]) & np.isfinite(x["TIME"])
        f = x["PDCSAP_FLUX"][ok].astype(float)
        t = x["TIME"][ok].astype(float)
        f = 1 + (f / np.median(f) - 1) * crowded.scale(tic, sector)
        k = np.zeros(len(t), bool) if P is None else crowded.busy(tic, P, t)
        return t[~k], f[~k], 2 * MIN

    with cf.ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, d.sector, d.key))


@nb.njit(cache=True)
def _score(t, y, w, Q, start, n, model, P, T):
    """for every trial (P, T of transit 0) and every window: sums a and b of the likelihood a x - b x^2 / 2 of the depth x"""
    K = len(n)
    a = np.zeros((len(P), K))
    b = np.zeros((len(P), K))
    c = len(model) // 2
    m = np.zeros(int(np.max(start[1:] - start[:-1])))
    for q in range(len(P)):
        for k in range(K):
            s, e = start[k], start[k + 1]
            mid = T[q] + n[k] * P[q]
            p0 = p1 = p2 = aa = bb = 0.0
            for i in range(s, e):
                x = abs(t[i] - mid) / STEP
                j = int(x)
                v = 0.0
                if c + j + 1 < len(model):
                    v = model[c + j] + (x - j) * (model[c + j + 1] - model[c + j])
                m[i - s] = v
                if v != 0.0:
                    aa += w[k] * v * y[i]
                    bb += w[k] * v * v
                    p0 += v * Q[i, 0]
                    p1 += v * Q[i, 1]
                    p2 += v * Q[i, 2]
            a[q, k] = aa  # y is already free of the parabola
            b[q, k] = bb - w[k] * (p0 * p0 + p1 * p1 + p2 * p2)
    return a, b


def windows(series, P, T, D):
    """cut the light curves (time, brightness, exposure in days) into one window per transit and remove a parabola from each.
    Points far above the star's level are flares, points far below it outside the transit are glitches."""
    half = 1.5 * D + 0.08
    out = []
    for t, f, exp in series:
        f = f / np.median(f) if abs(np.median(f)) > 0.5 else f + 1
        o = np.argsort(t)
        t, f = t[o], f[o]
        noise = 1.4826 * np.median(np.abs(np.diff(f) - np.median(np.diff(f)))) / 2**0.5
        for n in range(int(np.ceil((t[0] - T) / P)), int(np.floor((t[-1] - T) / P)) + 1):
            i, j = np.searchsorted(t, [T + n * P - half, T + n * P + half])
            x, y = t[i:j] - T - n * P, f[i:j]
            inside = np.abs(x) < D / 2
            if inside.sum() < 0.6 * D / exp or min((x < -D / 2).sum(), (x > D / 2).sum()) < 0.3 * half / exp:
                continue
            k = np.ones(len(x), bool)
            for _ in range(6):
                base = k & (np.abs(x) > 0.6 * D)
                if base.sum() < 6:
                    break
                r = y - np.polyval(np.polyfit(x[base], y[base], 2), x)
                s = max(noise, 1.4826 * np.median(np.abs(r[base])))
                new = (r < 4 * s) & ((r > -5 * s) | (np.abs(x) < 0.6 * D))
                if (new == k).all():
                    break
                k = new
            if (k & inside).sum() < 0.6 * D / exp or base.sum() < 6:
                continue
            x, y, r = x[k], y[k], r[k]
            q = np.linalg.qr(np.vander(x / half, 3))[0]
            y = y - 1
            out.append(
                dict(n=n, t=x + T + n * P, y=y - q @ (q.T @ y), Q=q, s=s, exp=exp, r=r[np.abs(x) > 0.6 * D])
            )
    return out


def red(W, D):
    """how much noisier the mean over one transit is than white noise would make it"""
    z = []
    for w in W:
        m = max(1, int(round(D / w["exp"])))
        r = w["r"][: len(w["r"]) // m * m].reshape(-1, m).mean(1)
        z.append(r / w["s"] * m**0.5)
    return max(1.0, 1.4826 * np.median(np.abs(np.concatenate(z))))


def shapes(P, D, depth, M, R):
    """planet models with the star's density, on a fine grid of times, with the log of their prior"""
    x = np.arange(0, 1.6 * D + 0.03, STEP)
    x = np.concatenate([-x[:0:-1], x])
    o = []
    for rho in (0.72, 0.85, 1.0, 1.18, 1.38):
        for b in np.linspace(0, 1, 11):
            m = -fit.model(x, P, depth**0.5, b, M, R, rho, exp=0)
            if m.max() > 0:
                o.append((m / m.max(), -0.5 * (np.log(rho) / 0.15) ** 2))
    return o


def smear(m, exp):
    """the model averaged over one exposure"""
    n = max(1, int(round(exp / STEP)) | 1)
    return np.convolve(m, np.ones(n) / n, "same")


def pack(W, n0, beta):
    """the windows with the same exposure in flat arrays, with transits counted from transit n0"""
    o = []
    for exp in sorted({w["exp"] for w in W}):
        g = [w for w in W if w["exp"] == exp]
        cat = lambda c: np.concatenate([w[c] for w in g])
        start = np.concatenate([[0], np.cumsum([len(w["t"]) for w in g])])
        weight = np.array([1 / (beta * w["s"]) ** 2 for w in g])
        o.append(
            (cat("t"), cat("y"), weight, cat("Q"), start, np.array([w["n"] - n0 for w in g], float), exp)
        )
    return o


def score(groups, m, P, T):
    r = [_score(t, y, w, Q, s, n, smear(m, exp), P, T) for t, y, w, Q, s, n, exp in groups]
    return -np.concatenate([a for a, _ in r], 1), np.concatenate([b for _, b in r], 1)


def logl(a, b):
    """log-likelihood with the depth integrated out"""
    z = a / np.sqrt(np.maximum(b, 1e-30))
    return np.where(a > 0, z * z / 2, -z * z / 2) - 0.5 * np.log(np.maximum(b, 1e-30))


def grid(x, y):
    return (v.ravel() for v in np.meshgrid(x, y, indexing="ij"))


def bridge(series, m, D, M, R):
    """the period and date that fit light curves far in time from those that gave m, where several periods can be possible;
    also the share of the likelihood that belongs to other periods"""
    W = windows(series, m["P"], m["T0"], D)
    n = np.array([w["n"] for w in W])
    wide = 6 * m["P_err"]
    steps = int(np.ceil(wide * np.abs(n).max() / min(D / 8, 2 * MIN)))
    if steps < 2:
        return m["P"], m["T0"], 0.0
    e, p = grid(np.linspace(-3, 3, 9) * m["T0_err"], np.arange(-steps, steps + 1) / steps * wide)
    shape = shapes(m["P"], D, 1e-3, M, R)[27][0]
    a, b = score(pack(W, 0, red(W, D)), shape, m["P"] + p, m["T0"] + e)
    L = logl(a.sum(1), b.sum(1))  # these light curves include the first ones
    q = np.exp(L - L.max())
    i = q.argmax()
    far = np.abs(p - p[i]) * np.abs(n).max() > 22 * MIN
    return m["P"] + p[i], m["T0"] + e[i], q[far].sum() / q.sum()


def measure(series, P, T, D, M, R, read=None, draws=400, seed=0):
    """series: list of (time, brightness, exposure), P and T: period and date to start from, D: duration, in days; M, R: the star.
    read: how many of the first light curves gave P and T, all by default. The others may be years away, where P is less certain.
    If they leave more than one period possible they are not used. Returns the period, the date of a transit in the middle of the data,
    their errors, and the share of the other possible periods."""
    other = 0.0
    if read is not None and read < len(series):
        first = measure(series[:read], P, T, D, M, R, draws=draws, seed=seed)
        P, T, other = bridge(series, first, D, M, R)
        if other > 0.05:  # the gap is too long to count the transits across it
            return first | dict(other=other)
    W = windows(series, P, T, D)
    n = np.array([w["n"] for w in W])
    info = np.array([1 / w["s"] ** 2 / w["exp"] for w in W])
    n0 = int(
        round(np.average(n, weights=info))
    )  # around this transit, date and period have independent errors
    spread = max(np.sqrt(np.average((n - n0) ** 2, weights=info)), 0.5)
    T = T + n0 * P
    groups = pack(W, n0, red(W, D))
    S = shapes(P, D, 1e-3, M, R)
    centre, near = np.zeros(2), np.array([22 * MIN, 22 * MIN / spread])
    for turn in range(4):
        g = np.linspace(-1, 1, 25 if turn else 31)
        e, p = grid(centre[0] + g * near[0], centre[1] + g * near[1])
        some = range(len(S)) if turn else range(22, 33, 2)  # first look at the star's own density only
        ab = [score(groups, S[i][0], P + p, T + e) for i in some]
        L = np.array([logl(a.sum(1), b.sum(1)) + S[i][1] for i, (a, b) in zip(some, ab)])
        q = np.exp(L - L.max()).sum(0)
        q /= q.sum()
        new = np.array([(q * e).sum(), (q * p).sum()])
        sd = np.sqrt([(q * (e - new[0]) ** 2).sum(), (q * (p - new[1]) ** 2).sum()])
        if turn < 3:
            centre = new
            near = np.maximum(5 * sd, 0.05 * near)
    rng = np.random.default_rng(seed)
    K = len(W)
    draw = np.stack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(draws)]).astype(float)
    B = np.array([logl(draw @ a.T, draw @ b.T) + S[i][1] for i, (a, b) in zip(some, ab)])  # shape, draw, grid
    B = np.exp(B - B.max((0, 2), keepdims=True)).sum(0)
    B /= B.sum(1, keepdims=True)
    err = np.maximum(sd, [(B @ e).std(), (B @ p).std()])
    i, j = np.unravel_index(L.argmax(), L.shape)
    a, b = ab[i][0][j].sum(), ab[i][1][j].sum()
    return dict(
        P=P + new[1],
        P_err=err[1],
        T0=T + new[0],
        T0_err=err[0],
        depth=a / b,
        snr=a / b**0.5,
        transits=K,
        other=other,
    )
