"""Does a signal reappear in the sectors that the search never read?

The period of a signal seen in one sector drifts by hours a year later, so every period and date that the read data allow is tried.
The probability is the share of wrong phases that do as well with the same freedom.
usage: unread.py in.parquet out.parquet nproc   in: tic, P, ep, d"""

import sys, os, warnings, functools

os.environ["OMP_NUM_THREADS"] = os.environ["NUMBA_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
import paths
import numpy as np, pandas as pd, numba as nb, concurrent.futures as cf, ffi, fold2

DT = fold2.DT


@functools.cache
def lists():
    return pd.read_parquet(paths.STARS).set_index("tic"), pd.read_parquet(paths.LIGHT_CURVES)


@nb.njit(cache=True)
def total(A, B, t0, n, P, E, L, shift, dt):
    best = -1e9
    o = (0.0, 0.0, 0.0, 0.0, 0.0)
    for q in range(len(P)):
        a = 0.0
        b = 0.0
        for s in range(len(t0)):
            e = E[q] + shift
            k = int(np.ceil((t0[s] - e) / P[q]))
            while True:
                i = int((e + k * P[q] - t0[s]) / dt + 0.5)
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
            o = (z, a / b, b, P[q], E[q])
    return best, o


def stack(S):
    R = []
    for s, kind, t, y, e in S:
        t, y, e = (np.asarray(v, float) for v in (t, y, e))
        k = np.round((t - t[0]) / DT).astype(int)
        g = np.isfinite(y) & np.isfinite(e) & (e > 0)
        A, B = np.zeros(k[-1] + 1), np.zeros(k[-1] + 1)
        A[k[g]] = y[g] / e[g] ** 2
        B[k[g]] = 1 / e[g] ** 2
        R.append((t[0], A, B))
    n = np.array([len(r[1]) for r in R])
    A = np.zeros((len(R), n.max()))
    B = A.copy()
    for i, r in enumerate(R):
        A[i, : n[i]], B[i, : n[i]] = r[1], r[2]
    return A, B, np.array([r[0] for r in R]), n


def test(U, G, L, D, P, N, rng):
    v, o = total(*U, G[:, 0], G[:, 1], L, 0.0, DT)
    lo = min(1.5 * D, P / 3)
    sh = rng.uniform(lo, P - lo, N)
    q = [total(*U, G[:, 0], G[:, 1], L, z, DT) for z in sh]
    j = L.argmin()
    f = lambda z: total(*U, G[j : j + 1, 0], G[j : j + 1, 1], L[j : j + 1], z, DT)[1]
    nul = np.array([f(z)[1] for z in sh])
    err = 1.4826 * np.median(np.abs(nul - np.median(nul)))
    return v, o, np.array([a[0] for a in q]), max(err, o[2] ** -0.5 if o[2] > 0 else 9)


def one(x, N=3000):
    tic, P, ep, dd = x
    T, K = lists()
    s = T.loc[tic]
    k = K[K.tic == tic].sort_values("sector")
    D = fold2.DUR[dd] * DT
    o = dict(tic=tic, P=P)
    try:
        S = ffi.star_data(tic, list(zip(k.sector, k.key)), D, (float(s.RA_OBJ), float(s.DEC_OBJ)))
        I, U = [z for z in S if z[1].startswith("2")], [z for z in S if not z[1].startswith("2")]
        o["new"] = ",".join(f"{z[0]}{z[1][0]}" for z in U)
        rng = np.random.default_rng(tic)
        si = stack(I)
        ends = [z[2][0] for z in S] + [z[2][-1] for z in S]
        a, b = si[2].min(), max(z[2][-1] for z in I)
        c0 = ep + np.round(((a + b) / 2 - ep) / P) * P
        inn = (b - a) / P
        far = max(abs(np.array(ends) - c0)) / P + 1
        st = 0.35 * D / far
        w = 2 * D / max(inn, 2)
        m = int(np.ceil(w / st))
        o["np"] = 2 * m + 1
        if m > 6000:
            return dict(o, note="period too uncertain")
        ps = P + np.arange(-m, m + 1) * st
        es = np.arange(-4, 5) * DT
        G = np.array([(p, c0 + e) for p in ps for e in es])
        z = np.array(
            [
                (lambda r: r[1][0] * abs(r[1][0]))(
                    total(*si, G[i : i + 1, 0], G[i : i + 1, 1], np.zeros(1), 0.0, DT)
                )
                for i in range(len(G))
            ]
        )
        L = z.max() - z
        g = L < 9
        G, L = G[g], L[g]
        o["ng"] = len(G)
        v, r, nul, err = test(si, G, L, D, P, 60, rng)
        j = L.argmin()
        d0 = total(*si, G[j : j + 1, 0], G[j : j + 1, 1], L[j : j + 1], 0.0, DT)[1][1]
        o.update(in_z=r[0], in_dep=d0, in_err=err)
        if U:
            u = stack(U)
            v, r, nul, err = test(u, G, L, D, P, 100, rng)
            if (nul >= v).mean() <= 0.02:  # only then are more phases worth their time
                v, r, nul, err = test(u, G, L, D, P, N, rng)
            o.update(
                un_z=r[0],
                un_dep=r[1],
                un_err=err,
                p=float((nul >= v).mean()),
                v=v,
                vmax=nul.max(),
                exp=d0 / err,
                diff=(r[1] - d0) / np.hypot(err, o["in_err"]),
                P2=r[3],
                ep2=r[4],
                un_n=r[2] / np.median(u[1][u[1] > 0]),
            )
    except Exception as e:
        o["fail"] = repr(e)[:200]
    return o


if __name__ == "__main__":
    q = pd.read_parquet(sys.argv[1])
    r = []
    lists()  # shared by the processes
    with cf.ProcessPoolExecutor(int(sys.argv[3])) as ex:
        for y in ex.map(one, [(int(x.tic), float(x.P), float(x.ep), int(x.d)) for x in q.itertuples()]):
            r.append(y)
            pd.DataFrame(r).to_parquet(sys.argv[2])
    r = pd.DataFrame(r)
    print(len(r), "done,", (r.p < 1 / 1500).sum(), "reappear with p < 1/1500")
