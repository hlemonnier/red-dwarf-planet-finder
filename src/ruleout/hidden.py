"""Which companion stars could still hide next to a target: what its position, its speed and its picture in Gaia DR4 allow.

usage: hidden.py TIC,TIC (default: the nine). Needs the environment of odds.py, because the prior on companions is the package's.

This is not one of the thirteen checks. It was written after they were run, when check 13 showed that the star of the strongest
signal accelerates. A planet that crosses a hidden companion instead of the target is the main way for that signal to be wrong.

For each mass and separation, companions are drawn on random orbits. Each one moves the target in the sky and along the line of
sight, and would show up in Gaia's residual image or catalogue. The draws are weighted by the likelihood of the single position
and speed measurements, relative to targets without a companion star, which may have a planet or a brown dwarf."""

import json, os, sys, time
import archives, paths
import numpy as np, pandas as pd, requests
from numba import njit, prange
from scipy.optimize import minimize
from stars import mass

JUPITER = 1 / 1047.57
SEEN = pd.read_csv(
    "results/ruleout/gaia_completeness.csv"
)  # made with the first signals, valid for all stars
RINGS = sorted(SEEN.arcsec_from.unique())
# mass and absolute G magnitude of GJ 887, GJ 436, GJ 411, GJ 876, Barnard's star, GJ 1061, Proxima and TRAPPIST-1 (Gaia DR4)
YARDSTICK = [(0.49, 8.97), (0.44, 9.68), (0.39, 9.55), (0.346, 10.56), (0.162, 11.93), (0.125, 13.19), (0.122, 13.45), (0.09, 15.15)]  # fmt: skip


def numbers(s):
    return np.array(
        [float(x) if x.strip() not in ("null", "") else np.nan for x in str(s).strip('()"').split(",")]
    )


def positions(source):
    """one line per CCD: transit, year from 2017.5, scan angle, parallax factor, colour factor, position (mas), error"""
    rows = []
    for i, r in archives.epochs(source, "EPOCH_ASTROMETRY").iterrows():
        if pd.isna(r.centroid_pos_al) or str(r.multipeak).lower() == "true":
            continue
        w, e, a, c = (
            numbers(r[k])
            for k in ("centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle", "colour_factor_al")
        )
        use = np.array([x.strip() == "true" for x in str(r.used_by_agis_al).strip("()").split(",")])
        t = (numbers(r.obs_time_tcb) + np.nan_to_num(r.obs_time_bary_corr)) / 1e9 / 86400 / 365.25 - 7.5
        for j in np.flatnonzero(use & np.isfinite(w + e + a)):
            rows.append((i, t[j], a[j], r.parallax_factor_al, np.nan_to_num(c[j]), w[j], e[j]))
    return pd.DataFrame(rows, columns="transit t angle factor colour w e".split())


def design(d, order):
    """position, parallax, proper motion and colour; then acceleration (order 1) and its change (order 2)"""
    s, c, t = np.sin(np.radians(d.angle)), np.cos(np.radians(d.angle)), d.t
    X = [s, c, d.factor, s * t, c * t, d.colour]
    if order > 0:
        X += [s * t**2 / 2, c * t**2 / 2]
    if order > 1:
        X += [s * t**3 / 6, c * t**3 / 6]
    return np.array(X).T


def whiten(d, X, noise):
    """divides by the errors: per CCD (added noise 1) and common to the CCDs of a transit (added noise 2)"""
    Y, logdet = np.empty((len(d), X.shape[1] + 1)), 0
    A = np.column_stack([X, d.w])
    for k in d.groupby("transit").indices.values():
        L = np.linalg.cholesky(np.diag(d.e.to_numpy()[k] ** 2 + noise[0] ** 2) + noise[1] ** 2)
        Y[k] = np.linalg.solve(L, A[k])
        logdet += 2 * np.log(np.diag(L)).sum()
    return Y[:, :-1], Y[:, -1], logdet


def fit(d, order, noise=None):
    """best parameters, errors, noise and -2 ln(likelihood)"""

    def solve(noise):
        X, y, logdet = whiten(d, design(d, order), noise)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return b, np.sqrt(np.diag(np.linalg.inv(X.T @ X))), ((y - X @ b) ** 2).sum() + logdet

    if noise is None:
        o = minimize(
            lambda p: solve(np.exp(p))[2],
            np.log([0.05, 0.06]),
            method="Nelder-Mead",
            options=dict(xatol=0.02, fatol=0.05),
        )
        noise = np.exp(o.x)
    return *solve(noise), noise


def clean(d):
    for _ in range(4):
        b, _, _, noise = fit(d, 2)
        z = np.abs(d.w - design(d, 2) @ b) / np.sqrt(d.e**2 + (noise**2).sum())
        if z.max() < 5:
            break
        d = d[z < 5].reset_index(drop=True)
    return d


def by_transit(d, noise):
    """one number per transit, with the colour term taken out: year, sine and cosine of the scan, parallax factor, position, error"""
    b, *_ = fit(d, 2, noise)
    rows = []
    for _, g in d.groupby("transit"):
        v = 1 / (g.e**2 + noise[0] ** 2)
        a = np.radians(g.angle.mean())
        y = ((g.w - b[5] * g.colour) * v).sum() / v.sum()
        rows.append(
            (g.t.mean(), np.sin(a), np.cos(a), g.factor.iloc[0], y, np.sqrt(1 / v.sum() + noise[1] ** 2))
        )
    return np.array(rows).T


def speeds(source):
    d = archives.epochs(source, "EPOCH_PARAMETERS_RVS_SINGLE")
    if len(d):
        d = d[(d.rv_invalid_reason == 0) & np.isfinite(d.radial_velocity) & (d.outlier_status != 1)]
    if len(d) < 8:
        return np.zeros((3, 0))
    t, v, e = (d[k].to_numpy(float) for k in ("obs_time_rv", "radial_velocity", "radial_velocity_error"))
    t = t / 365.25 - 7.5
    X = np.array([np.ones(len(t)), t]).T
    b = np.linalg.lstsq(X / e[:, None], v / e, rcond=None)[0]
    chi2 = (((v - X @ b) / e) ** 2).sum() / (len(t) - 2)
    return np.array([t, v - b[0], e * np.sqrt(max(1, chi2))])


def picture(source):
    """largest residual in rings of 0.05 arcsec around the star (electrons per second and pixel), infinite where there is no image"""
    p = f"{archives.D}residual_{source}.fits"
    if not os.path.exists(p):
        ask = dict(RETRIEVAL_TYPE="RESIDUAL_IMAGE", ID=f"Gaia DR4 {source}", FORMAT="fits")
        ask |= dict(DATA_STRUCTURE="DATAMODEL_STANDARD", RELEASE="Gaia DR4")
        for i in range(4):  # the archive answers with an error for a star without image too
            r = requests.get("https://gea.esac.esa.int/data-server/data", params=ask, timeout=300)
            if r.content[:6] == b"SIMPLE":
                break
            time.sleep(10)
        open(p, "wb").write(r.content if r.ok and r.content[:6] == b"SIMPLE" else b"")
    ring = np.full(30, np.inf)
    if os.path.getsize(p):
        from astropy.io import fits

        h = fits.open(p)
        y, x = np.indices(h[1].data.shape)
        k = (np.hypot(x - 50.5, y - 50.5) * 0.03 / 0.05).astype(int)
        for i in range(2, 25):  # nearer than 0.1 arcsec the image is the core of the star
            if np.median(h[3].data[k == i]) >= 20:
                ring[i] = np.nanmax(np.abs(h[1].data[k == i]))
    return ring


@njit(fastmath=True)
def place(o, t):
    """the companion: north and east of the target (au), its speed away from us (au per year) and its distance behind the target"""
    a, e, b, n, M0, A, B, C, F, G, H = o
    u = (M0 + n * t) % (2 * np.pi)
    E = u + e * np.sin(u)
    for _ in range(30):
        s = (E - e * np.sin(E) - u) / (1 - e * np.cos(E))
        E -= s
        if abs(s) < 1e-8:
            break
    X, Y = np.cos(E) - e, b * np.sin(E)
    k = n / (1 - e * np.cos(E))
    return (
        a * (A * X + F * Y),
        a * (B * X + G * Y),
        a * (H * b * np.cos(E) - C * np.sin(E)) * k,
        a * (C * X + H * Y),
    )


@njit(parallel=True, fastmath=True)
def draw(M, m, a, light, N, seed, plx, S, V, Q, R, y, ring, flux, catalogue):
    """for N random orbits: -2 ln L of the positions and speeds, chance that Gaia misses the companion, -2 ln L with a free curve,
    and the acceleration that the companion gives to the target (mas per year squared)"""
    T = S.shape[1]
    out = np.empty((N, 4))
    P = np.sqrt(a**3 / (M + m))
    n = 2 * np.pi / P
    q = m / (M + m)
    for i in prange(N):
        np.random.seed(seed + i)
        e = 0.9 * np.sqrt(np.random.random())
        ci = 2 * np.random.random() - 1
        w, W, M0 = (
            2 * np.pi * np.random.random(),
            2 * np.pi * np.random.random(),
            2 * np.pi * np.random.random(),
        )
        si, b = np.sqrt(1 - ci * ci), np.sqrt(1 - e * e)
        cw, sw, cW, sW = np.cos(w), np.sin(w), np.cos(W), np.sin(W)
        A, B = cw * cW - sw * sW * ci, cw * sW + sw * cW * ci  # north, east
        F, G = -sw * cW - cw * sW * ci, -sw * sW + cw * cW * ci
        C, H = sw * si, cw * si

        o = (a, e, b, n, M0, A, B, C, F, G, H)
        north, east = place(o, 0.0)[:2]
        sep = np.hypot(north, east) * plx / 1000
        shift = q - light / (1 + light) if sep < 0.25 else q
        r = np.empty(T)
        for j in range(T):
            x = place(o, S[0, j])
            r[j] = (y[j] + shift * plx * (x[0] * S[2, j] + x[1] * S[1, j])) / S[5, j]
        c = 0.0
        for j in range(T):
            c += r[j] * r[j]
        for k in range(Q.shape[1]):
            z = 0.0
            for j in range(T):
                z += r[j] * Q[j, k]
            c -= z * z
        if V.shape[1]:  # the lines of two similar stars blend, and their mean speed stays the same
            pull = q if light < 0.2 else 0.0
            s0 = s1 = s2 = 0.0
            for j in range(V.shape[1]):
                v = V[1, j] + 4.74047 * pull * place(o, V[0, j])[2]
                h = 1 / V[2, j] ** 2
                s0, s1, s2 = s0 + h, s1 + h * v, s2 + h * v * v
            c += s2 - s1 * s1 / s0
        x0, x1 = place(o, -2.6), place(o, 2.6)
        moved = np.hypot(x1[0] - x0[0], x1[1] - x0[1]) * plx / 1000
        # a point source, 0.1 arcsec wide, smeared by its motion
        peak = 0.079 * flux * light * 0.1 / (0.1 + moved)
        unseen = 1.0
        for x in (x0, place(o, 0.0), x1):
            at = np.hypot(x[0], x[1]) * plx / 1000
            if int(at / 0.05) < len(ring) and peak > 3 * ring[int(at / 0.05)]:
                unseen = 0.0
        if sep > catalogue[0, 0]:
            unseen *= 1 - catalogue[1, np.searchsorted(catalogue[0], sep) - 1]
        out[i, 0], out[i, 1] = c, unseen
        # the same with a free acceleration and change of acceleration, as if a planet made what the star does not
        f = c
        for k in range(R.shape[1]):
            z = 0.0
            for j in range(T):
                z += r[j] * R[j, k]
            f -= z * z
        true = np.sqrt(north**2 + east**2 + place(o, 0.0)[3] ** 2)
        out[i, 2] = f
        out[i, 3] = 4 * np.pi**2 * m * np.hypot(north, east) / true**3 * plx
    return out


class Star:
    def __init__(self, r, mass):
        d = clean(positions(r.source_id))
        self.fits = [fit(d, k) for k in range(3)]
        noise = self.fits[2][3]
        self.S = by_transit(d, noise)
        t, s, c, f, w, e = self.S
        X = np.array([s, c, f, s * t, c * t]).T / e[:, None]
        curve = np.array([s * t**2, c * t**2, s * t**3, c * t**3]).T / e[:, None]
        q = np.linalg.qr(np.column_stack([X, curve]))[0]
        self.Q, self.R = np.ascontiguousarray(q[:, :5]), np.ascontiguousarray(q[:, 5:])
        b = np.linalg.lstsq(X, w / e, rcond=None)[0]
        self.y = w - X @ b * e
        self.V = speeds(r.source_id)
        self.plx, self.M = self.fits[1][0][2], mass
        self.ring = picture(r.source_id)
        self.magnitude = r.phot_g_mean_mag
        self.G = r.phot_g_mean_mag + 5 * np.log10(self.plx / 100)
        self.flux = 10 ** (0.4 * (25.8010 - r.phot_g_mean_mag))
        self.tic, self.source, self.n = r.tic, r.source_id, len(self.y)
        # the likelihoods are given relative to the same star without any companion
        self.zero, _, self.best, _ = self.chi2(1e-9, 1.0, 0.0, 99.0, 1)[0]

    def chi2(self, m, a, light, dg, N, seed=0):
        return draw(
            self.M, m, a, light, N, seed, self.plx, self.S, self.V, self.Q, self.R, self.y, self.ring, self.flux, self.catalogue(dg)
        )  # fmt: skip

    def catalogue(self, dg):
        """from which separation on (first line) and how often (second line) the catalogue has a star fainter by dg"""
        t = SEEN[(SEEN.fainter_from <= dg) & (dg < SEEN.fainter_to)]
        share = t.share.to_numpy() if len(t) and self.magnitude + dg < 20.5 else np.zeros(len(RINGS))
        far = 0.99 if self.magnitude + dg < 20.5 else 0.0  # beyond 5 arcsec the glare is gone
        return np.array([[*RINGS, 5.0], [*share, far]])


def brightness(m, star):
    """how much fainter than the target a companion of mass m is, in T (as in the package) and in G: the faintest of two scales"""
    from triceratops.funcs import flux_relation

    dt = -2.5 * np.log10(flux_relation(np.array([m])) / flux_relation(np.array([star.M])))[0]
    x, g = np.array(sorted(YARDSTICK)).T
    x = np.log10(x)
    slope = (g[2] - g[0]) / (x[2] - x[0])
    G = np.interp(np.log10(m), x, g) + min(0, np.log10(m) - x[0]) * slope
    return dt, max(dt, G - star.G) if m < 0.9 * star.M else dt


def substellar(star, N=8000):
    """evidence of the targets without a companion star, by mass of the planet or brown dwarf: 6.5% of red dwarfs have a planet
    of 1 to 13 Jupiter masses within 20 au (Montet et al. 2014), extended to 0.3 and 0.3 au, and 1% a brown dwarf"""
    rows = []
    masses, seps = np.geomspace(0.3, 75, 24), np.geomspace(0.3, 20, 24)
    for m in masses:
        for a in seps:
            c = star.chi2(m * JUPITER, a, 0.0, 99.0, N)[:, 0]
            density = 0.032 if m < 13 else 0.01 / 0.76 / 1.82
            rows.append((m, a, density, np.exp(-(c - star.zero) / 2).mean()))
    d = pd.DataFrame(rows, columns=["jupiters", "au", "prior", "L"])
    cell = np.log10(masses[1] / masses[0]) * np.log10(seps[1] / seps[0])
    d["p"] = d.prior * cell * d.L
    return d, 1 - (d.prior * cell).sum() + d.p.sum()


def stars(star, base, N=20000):
    """for each mass and separation of a companion star: the share of orbits that Gaia leaves, weighted by likelihood"""
    from triceratops.priors import lnprior_bound_EB, lnprior_bound_TP

    edges = np.geomspace(0.05, 3000, 51)
    mid = np.sqrt(edges[1:] * edges[:-1])
    at = edges * star.plx / 1000
    prior = {}
    with np.errstate(divide="ignore"):
        for k, f in (("planet", lnprior_bound_TP), ("binary", lnprior_bound_EB)):
            prior[k] = np.diff(np.exp(f(star.M, star.plx, at)))
    rows = []
    for m in np.r_[np.geomspace(min(0.08, 0.8 * star.M), 0.95 * star.M, 7), star.M]:
        dt, dg = brightness(m, star)
        for i, a in enumerate(mid):
            c = star.chi2(m, a, 10 ** (-0.4 * dg), dg, (3 * N if a < 25 else N) if a > 4 else 1500, 1000 * i)
            L = np.exp(-(c[:, 0] - star.zero) / 2) / base
            # a star that pulls less than twice the measured acceleration, while a planet makes the rest, counts in full
            b, s = star.fits[1][0][6:8], star.fits[1][1][6:8]
            quiet = (c[:, 2] < star.best + 12) & (c[:, 3] < 2 * np.hypot(*b) + 3 * s.max())
            hidden = c[:, 1]
            rows.append(
                (m, dt, dg, a, prior["planet"][i], prior["binary"][i], hidden.mean(), (hidden * np.maximum(L, quiet)).mean())
            )  # fmt: skip
    return pd.DataFrame(rows, columns="mass dT dG au planet binary unseen left".split())


def summary(star, sub, base, d):
    b, s, L1, _ = star.fits[1]
    j, sj = star.fits[2][0][8:], star.fits[2][1][8:]
    gain = star.fits[0][2] - L1
    q = sub.sort_values("jupiters").groupby("jupiters").p.sum().cumsum()
    q = q / q.iloc[-1]
    share = lambda k: (d[k] * d.left).sum() / d[k].sum()
    o = dict(
        tic=star.tic,
        dr4=star.source,
        transits=star.n,
        speeds=star.V.shape[1],
        image=bool(np.isfinite(star.ring).any()),
        accel_ra=b[6],
        accel_ra_err=s[6],
        accel_dec=b[7],
        accel_dec_err=s[7],
        accel_gain=gain,
        accel_sigma=float(np.sqrt(max(gain - 2, 0))),
        jerk_ra=j[0],
        jerk_dec=j[1],
        jerk_err=sj.max(),
        jerk_gain=L1 - star.fits[2][2],
        star_companions_left=share("planet"),
        star_companions_left_any_period=share("binary"),
    )
    for p, k in ((0.05, "puller_jupiters_5"), (0.5, "puller_jupiters_50"), (0.95, "puller_jupiters_95")):
        o[k] = np.interp(p, q, q.index) if gain > 14 else np.nan
    return o


if __name__ == "__main__":
    S = pd.read_parquet(paths.SIGNALS).drop_duplicates("tic").set_index("tic")
    k = archives.sources()
    k = k[k.role == "target"].drop_duplicates("tic").set_index("tic", drop=False)
    todo = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else S.index[S.kind == paths.NEW]
    rows = []
    for tic in todo:
        star = Star(k.loc[tic], mass(S.loc[tic]))
        sub, base = substellar(star)
        d = stars(star, base)
        d.to_parquet(f"{paths.WORK}out/hidden_{tic}.parquet")
        sub.to_parquet(f"{paths.WORK}out/puller_{tic}.parquet")
        rows.append(summary(star, sub, base, d) | dict(kind=S.kind[tic]))
        print(json.dumps({a: (float(f"{b:.4g}") if isinstance(b, float) else str(b)) for a, b in rows[-1].items()}), flush=True)  # fmt: skip
    pd.DataFrame(rows).to_csv(
        paths.RESULTS + ("hidden.csv" if len(sys.argv) < 2 else "hidden_part.csv"),
        index=False,
        float_format="%.5g",
    )
