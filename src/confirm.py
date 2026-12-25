"""Forward test. A signal found in the 2-minute data predicts the dates of its transits in other TESS sectors, where only the
full-frame images exist and which the search never read (QLP light curves, MIT). Is there a dip at the predicted dates?
The probability is measured on the same unseen data, by asking for the dip at 1,000 wrong phases.
usage: confirm.py signals.parquet out.parquet [n processes]"""

import sys, io, time, warnings, traceback, numpy as np, pandas as pd, requests, concurrent.futures as cf

warnings.filterwarnings("ignore")
from astropy.io import fits
import numba as nb, fold, gp, vet, vet_all, pipeline as pl

B = "https://stpubdata.s3.us-east-1.amazonaws.com/mast/hlsp/qlp/"
DT = fold.DT
N = 4200


def get(tic, s):
    i = f"{tic:016d}"
    u = f"{B}s{s:04d}/{i[:4]}/{i[4:8]}/{i[8:12]}/{i[12:]}/hlsp_qlp_tess_ffi_s{s:04d}-{i}_tess_v01_llc.fits"
    for k in range(5):  # only 404 means that the star was not observed, any other error is worth another try
        r = requests.get(u, timeout=60)
        if r.status_code in (200, 404):
            break
        time.sleep(2**k)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    d = fits.open(io.BytesIO(r.content), memmap=False)[1].data
    t, f = np.asarray(d["TIME"], float), np.asarray(d["SAP_FLUX"], float)
    k = (np.asarray(d["QUALITY"], int) == 0) & np.isfinite(t) & np.isfinite(f) & (f > 0)
    return (s, t[k], f[k] / np.median(f[k]) - 1) if k.sum() > 200 else None


def matched(t, f, P, ep, D):
    """depth information around every time of the 10-minute grid: a=sum(w y), b=sum(w), for a box of length D"""
    dt = np.median(np.diff(t))
    w = int(round(1.0 / dt))
    on = np.abs(vet.phase(t, P, ep)) < 0.75 * D
    y = vet.flat(f, win=w | 1, mask=on)
    s = 1.4826 * np.nanmedian(np.abs(y - np.nanmedian(y)))
    g = np.isfinite(y) & (y < 4 * s)
    t, y = t[g], -y[g]
    n = int(np.ceil((t[-1] - t[0]) / DT)) + 1
    T = t[0] + np.arange(n) * DT
    c = np.concatenate([[0], y.cumsum()])
    i, j = np.searchsorted(t, T - D / 2), np.searchsorted(t, T + D / 2)
    m = j - i
    a = c[j] - c[i]
    full = D / dt
    bad = m < 0.5 * full
    m = np.where(bad, 0, m)
    a = np.where(bad, 0, a)
    v = np.where(m > 0, a / np.maximum(m, 1), np.nan)
    e = max(
        1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))), s / np.sqrt(full)
    )  # scatter of the box means: white and correlated noise together
    return T[0], (a / np.maximum(m, 1) / e**2 * (m > 0)), (1.0 / e**2 * (m > 0)).astype(float)


@nb.njit(cache=True)
def total(A, B, t0, n, P, E, L, shift):
    """largest gain in -2 ln L over the periods and epochs allowed by the 2-minute data (less their loss L), for a common phase shift"""
    best = -1e9
    o = (0.0, 0.0, 0.0)
    for q in range(len(P)):
        a = 0.0
        b = 0.0
        for s in range(len(t0)):
            e = E[q] + shift
            k = int(np.ceil((t0[s] - e) / P[q]))
            while True:
                x = (e + k * P[q] - t0[s]) / DT
                i = int(x + 0.5)
                if i >= n[s]:
                    break
                if i >= 0:
                    a += A[s, i]
                    b += B[s, i]
                k += 1
        if b <= 0:
            continue
        z = a / np.sqrt(b)
        v = (z * z if z > 0 else -z * z) - L[q]
        if v > best:
            best = v
            o = (z, a / b, b)
    return best, o


def one(a):
    tic, P, ep, d, seen, tag, secmax = a
    out = dict(tic=tic, P=P, new_sec=0)
    try:
        with cf.ThreadPoolExecutor(16) as ex:
            Q = [
                x
                for x in ex.map(lambda s: get(tic, s), [s for s in range(1, 99) if s not in seen])
                if x is not None
            ]
        if not Q:
            return out
        F, X, t0, sec = vet_all.data(tic)
        A, B_ = pl.clean(*pl.ab_net(vet_all.model(tag, int(tic % 2)), F, X), F)
        A, B_ = A[:, d].astype(float), B_[:, d].astype(float)
        D = fold.DUR[d] * DT
        tr = t0.min()
        e0 = (ep - tr) % P
        M = [matched(t, f, P, ep, D) for _, t, f in Q]
        ends = [x[0] for x in M] + [t0.min(), t0.max() + 27]
        c0 = ep + np.round((t0.mean() - ep) / P) * P  # reference transit near the middle of the 2-minute data
        inn = (t0.max() + 27 - t0.min()) / P
        far = max(abs(np.array(ends) - c0)) / P + 10
        w = 2.0 * D / max(inn, 3)
        st = 0.35 * D / far
        ps = P + np.arange(-np.ceil(w / st), np.ceil(w / st) + 1) * st
        if len(ps) > 4000:
            return dict(out, new_sec=len(Q), note="period too uncertain")
        es = np.arange(-3, 4) * DT
        G = []
        for p in ps:
            for x in es:
                a_, b_, _, _ = fold.exact(A, B_, t0, p, (c0 + x - tr) % p)
                G.append((p, c0 + x, a_ * abs(a_) / b_ if b_ > 0 else -1e9))
        G = np.array(G)
        L = G[:, 2].max() - G[:, 2]
        k = L < 9
        G, L = G[k], L[k]
        n = np.array([len(x[1]) for x in M])
        AA = np.zeros((len(M), n.max()))
        BB = AA.copy()
        for i, x in enumerate(M):
            AA[i, : n[i]] = x[1]
            BB[i, : n[i]] = x[2]
        T = np.array([x[0] for x in M])
        v, o = total(AA, BB, T, n, G[:, 0], G[:, 1], L, 0.0)
        lo = 1.5 * D
        rng = np.random.default_rng(int(tic))
        sh = rng.uniform(lo, P - lo, 1000) if P > 3.5 * D else rng.uniform(0, P, 1000)
        z = np.array([total(AA, BB, T, n, G[:, 0], G[:, 1], L, x)[0] for x in sh])
        ntr = int(round(o[2] / max(np.median(BB[BB > 0]), 1e-9))) if o[2] > 0 else 0
        dep_in = G[0, 0] * 0 + (lambda q: q[0] / q[1])(fold.exact(A, B_, t0, P, e0))
        exp = dep_in * np.sqrt(o[2]) if o[2] > 0 else np.nan
        return dict(
            out,
            new_sec=len(Q),
            new_ntr=ntr,
            new_S=o[0],
            new_dep=o[1],
            in_dep=dep_in,
            exp_S=exp,
            new_p=float((z >= v).mean()),
            ngrid=len(G),
            new_null=float(np.sqrt(max(np.percentile(z, 95), 0))),
            sectors_new=",".join(str(x[0]) for x in Q),
        )
    except Exception:
        return dict(out, err=traceback.format_exc()[-400:])


if __name__ == "__main__":
    v = pd.read_parquet(sys.argv[1])
    K = pd.read_parquet("data/todo.parquet")
    K = K[K.tic.isin(v.tic)].groupby("tic").sector.apply(set)
    J = [
        (int(x.tic), float(x.P), float(x.ep), int(x.d), K.get(x.tic, set()), "final", 98)
        for x in v.itertuples()
    ]
    with cf.ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
        r = list(ex.map(one, J))
    o = pd.DataFrame(r)
    o.to_parquet(sys.argv[2])
    print(
        len(o),
        "with unseen data",
        (o.new_sec > 0).sum(),
        "errors",
        o.err.dropna().head(2).tolist() if "err" in o else 0,
    )
