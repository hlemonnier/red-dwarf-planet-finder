"""Star-level pipeline shared by the injection test and the real search."""

import numpy as np, torch, net, classic, gp, fold


def load_net(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    m = net.Net(ch=c["cfg"]["ch"], tl=c["cfg"]["tl"], H=c["cfg"]["H"])
    m.load_state_dict(c["sd"])
    return m.eval()


def ab_net(m, F, X):
    with torch.no_grad():
        o = []
        for j in range(0, len(F), 8):
            u, s = net.inputs(torch.tensor(F[j : j + 8]).float(), torch.tensor(X[j : j + 8]).float())
            a, b = m(u)
            ok = torch.isfinite(torch.tensor(F[j : j + 8, 0]))
            o.append(((a / s[..., None]).numpy(), (b / s[..., None] ** 2).numpy()))
    return np.concatenate([x[0] for x in o]), np.concatenate([x[1] for x in o])


def ab_med(F, win=217):
    a, b, s = classic.matched(torch.tensor(F).float(), win)
    return (a / s[..., None]).numpy(), (b / s[..., None] ** 2).numpy()


def ab_gp(F):
    r = []
    for f in F:
        try:
            r.append(gp.fit(f[0].astype(float))[:2])
        except Exception:
            r.append((np.zeros((6, F.shape[2]), np.float32),) * 2)
    return np.stack([x[0] for x in r]), np.stack([x[1] for x in r])


def clean(A, B, F):
    """no evidence where fewer than 40% of the data in the window exist, for every method alike"""
    ok = np.isfinite(F[:, 0]).astype(np.float32)
    c = np.concatenate([np.zeros((len(F), 1)), ok.cumsum(1)], 1)
    n = F.shape[2]
    i = np.arange(n)
    A = A.copy()
    B = B.copy()
    for d, w in enumerate(fold.DUR):
        k = (c[:, np.minimum(i + w - w // 2, n)] - c[:, np.maximum(i - w // 2, 0)]) < 0.4 * w
        A[:, d][k] = 0
        B[:, d][k] = 0
    return np.nan_to_num(A).astype(np.float32), np.nan_to_num(B).astype(np.float32)


def find(A, B, F, t0, M, R, k=5, pmin=0.5, pmax=30.0, itmax=6):
    """Blind search. A peak carried by one deep event (or by fewer than three transits) is not a planet detection: that event is
    set aside in the list of single events, masked, and the search starts again. Returns the peaks
    [S, P, epoch, duration index, depth, transits, share of the largest transit, noise factor, S without the largest, reduced chi2 of the depths] and the single events."""
    A, B = clean(A, B, F)
    n = A.shape[2]
    single = []
    for it in range(itmax + 1):
        res = fold.search(A, B, t0, M, R, pmin, pmax)
        p = fold.peaks(res, A, B, t0, k)
        out = []
        bad = None
        for q, r in enumerate(p):
            e = fold.events(A, B, t0, int(r[3]), r[1], r[2])
            if len(e) == 0:
                continue
            i = e[:, 3].argmax()
            a = e[:, 3].sum() - e[i, 3]
            b = e[:, 4].sum() - e[i, 4]
            x = e[:, 3].sum() / e[:, 4].sum()
            ch = ((e[:, 3] - x * e[:, 4]) ** 2 / e[:, 4]).sum() / max(len(e) - 1, 1)
            ok = len(e) >= 3 and e[i, 3] < 0.7 * e[:, 3].sum()
            if q == 0 and not ok:
                bad = (int(e[i, 0]), int(e[i, 2]), int(r[3]), e[i, 3] / np.sqrt(e[i, 4]), e[i, 3] / e[i, 4])
            if ok:
                out.append([*r, a / np.sqrt(b) / r[7] if b > 0 else 0, ch])
        if bad is None or it == itmax:
            break
        single.append(bad)
        s, i, d = bad[:3]
        for j, w in enumerate(fold.DUR):
            h = (fold.DUR[d] + w) // 2 + 1
            A[s, j, max(0, i - h) : i + h + 1] = 0
            B[s, j, max(0, i - h) : i + h + 1] = 0
    return np.array(out).reshape(-1, 10), single


def planet(F, t0, P, ep, rp, b, M, R, u=(0.25, 0.28)):
    """inject one planet with batman (independent of the profile used in training), two-minute sampling averaged on the grid. ep in days after t0.min()"""
    import batman

    p = batman.TransitParams()
    p.t0 = 0.0
    p.per = P
    p.rp = rp * 0.0091577 / R
    p.a = (M * (P / 365.25) ** 2) ** (1 / 3) / (0.00465047 * R)
    p.inc = np.degrees(np.arccos(min(b / p.a, 1)))
    p.ecc = 0.0
    p.w = 90.0
    p.u = list(u)
    p.limb_dark = "quadratic"
    out = F.astype(np.float64).copy()
    n = F.shape[2]
    tr = t0.min()
    dep = 0
    for s in range(len(F)):
        t = t0[s] - tr - ep + np.arange(n)[:, None] * fold.DT + (np.arange(5) - 2) * fold.DT / 5
        ph = (t + P / 2) % P - P / 2
        m = batman.TransitModel(p, np.sort(ph.ravel())).light_curve(p)
        q = np.empty(ph.size)
        q[np.argsort(ph.ravel())] = m
        q = q.reshape(ph.shape)
        out[s] = (1 + out[s]) * np.stack([q.mean(1)] * 3) - 1
        dep = max(dep, 1 - q.min())
    return out, dep
