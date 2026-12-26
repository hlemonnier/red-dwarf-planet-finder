"""The four stages of the search around Sun-like stars: build (light curves), train, infer (network), search.

V is the storage folder. A shard holds about 1,200 light curves of whole stars, all with even or all with odd TIC numbers."""

import os, time, json, math, numpy as np, pandas as pd

B = "https://stpubdata.s3.us-east-1.amazonaws.com/"
PER = 1200


def shards(todo, stars):
    """light curves in star order, even stars first, cut in shards of about PER light curves that never split a star"""
    todo = todo[~todo.tic.isin(stars.tic[stars.dwarf])]  # red dwarfs: only for long_sectors.py
    d = todo.assign(fold=todo.tic % 2).sort_values(["fold", "tic", "sector"]).reset_index(drop=True)
    n = d.groupby(["fold", "tic"], sort=True).size()
    out = []
    k = 0
    for f, m in n.groupby(level=0):
        s = (m.cumsum().values - 1) // PER
        q = np.repeat(s, m.values) + k
        out.append(q)
        k = q.max() + 1
    d["shard"] = np.concatenate(out)
    return d


def build(V, i, rows):
    """rows: list of (tic, sector, key)"""
    import http.client, threading, lcfast, concurrent.futures as cf

    p = f"{V}/lc/{i:04d}.npz"
    if os.path.exists(p):
        return i, -1, len(rows)
    os.makedirs(f"{V}/lc", exist_ok=True)
    loc = threading.local()

    def get(k):
        """one file, read straight into its buffer: half the processor time of requests"""
        for a in range(6):
            try:
                c = getattr(loc, "c", None)
                if c is None:
                    c = loc.c = http.client.HTTPSConnection(B[8:-1], timeout=60)
                c.request("GET", "/" + k)
                r = c.getresponse()
                if r.status != 200:
                    raise OSError(r.status)
                b = bytearray(int(r.headers["Content-Length"]))
                m, p = memoryview(b), 0
                while p < len(b):
                    n = r.readinto(m[p:])
                    if not n:
                        raise OSError("short read")
                    p += n
                r.read()
                return bytes(b)
            except Exception:
                loc.c = None
                time.sleep(0.3 * 2**a)

    def one(r):
        q = get(r[2])
        if q is None:
            return "download"
        try:
            o = lcfast.grid(q)
        except Exception as e:
            return "read " + repr(e)[:80]
        if o is None:
            return "too short"
        f, x = lcfast.split(o[0])
        return f[0], (f[1:] - f[0]).astype(np.float16), x.astype(np.float16), o[1]

    with cf.ThreadPoolExecutor(20) as ex:
        R = list(ex.map(one, rows))
    ok = [j for j, r in enumerate(R) if not isinstance(r, str)]
    M = pd.DataFrame([dict(tic=rows[j][0], sector=rows[j][1], **R[j][3]) for j in ok])
    bad = pd.DataFrame(
        [dict(tic=rows[j][0], sector=rows[j][1], why=r) for j, r in enumerate(R) if isinstance(r, str)]
    )
    if len(bad):
        bad.to_parquet(f"{V}/lc/{i:04d}.bad.parquet")
    M.to_parquet(f"{V}/lc/{i:04d}.parquet")
    np.savez(
        p,
        f=np.array([R[j][0] for j in ok], np.float32),
        h=np.array([R[j][1] for j in ok]),
        x=np.array([R[j][2] for j in ok]),
    )
    return i, len(ok), len(rows)


def load(V, i):
    z = np.load(f"{V}/lc/{i:04d}.npz")
    return z["f"], z["h"], z["x"]


def full(f, h):
    """three flux channels: mean, lowest and highest 2-minute value of each bin"""
    import torch

    return torch.cat([f[:, None], f[:, None] + h.float()], 1)


def warm(path, ch, tl, H):
    """network of the red-dwarf search with heads for longer transits, copied from the head of its longest duration"""
    import torch, net9 as net

    c = torch.load(path, map_location="cpu", weights_only=False)
    N = net.Net(ch=ch, tl=tl, H=H)
    sd = c["sd"]
    for k in range(len(net.DUR)):
        for p in ("weight", "bias"):
            sd[f"oa.{k}.{p}"] = c["sd"][f"oa.{min(k, 5)}.{p}"].clone()
    N.load_state_dict(sd)
    return N


def train(V, fold, minutes, ids, tag, init, c0={}):
    import torch, net9 as net, concurrent.futures as cf

    c = dict(bs=64, K=12, lr=1e-3, cmax=40.0, tl=4, H=24, ch=(48, 64, 96, 128, 192), wd=0.01)
    c.update(c0)
    t0 = time.time()
    dv = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(fold)
    torch.backends.cuda.matmul.allow_tf32 = True
    with cf.ThreadPoolExecutor(8) as ex:
        L = list(ex.map(lambda i: (*load(V, i), pd.read_parquet(f"{V}/lc/{i:04d}.parquet")), ids))
    M = pd.concat([x[3] for x in L], ignore_index=True)
    f, h, x = (torch.cat([torch.from_numpy(q[k]) for q in L]).to(dv) for k in range(3))
    del L
    assert (M.tic % 2 == fold).all()
    va = ((M.tic // 2) % 25 == 0).values
    print("loaded", tuple(x.shape), round(time.time() - t0), "s", flush=True)
    tr = torch.tensor(np.where(~va)[0], device=dv)
    vi = np.where(va)[0]
    vi = torch.tensor(vi[np.random.default_rng(0).permutation(len(vi))[: c.get("nval", 2048)]], device=dv)
    N = warm(init, c["ch"], c["tl"], c["H"]).to(dv)
    ema = warm(init, c["ch"], c["tl"], c["H"]).to(dv)
    opt = torch.optim.AdamW(N.parameters(), lr=c["lr"], weight_decay=c["wd"], betas=(0.9, 0.98))
    run = torch.compile(N) if dv == "cuda" else N

    def evaluate(m):
        r, rc, du = [], [], []
        for j in range(0, len(vi), 64):
            b = vi[j : j + 64]
            F = full(f[b], h[b])
            with torch.no_grad():
                g = torch.Generator(dv).manual_seed(j)
                l, a, b_, x_, q = net.loss(m, F, x[b], 6, g, dv == "cuda", c["cmax"])
                k = q["ok"]
                r.append(torch.stack([l[k], ((a - b_ * x_) / b_.sqrt())[k]], 1))
                du.append(q["d"][k])
                g = torch.Generator(dv).manual_seed(j)
                y, q = net.inject(F, 6, g, c["cmax"])
                A, B_, s = matched(y, 433)
                a, b_ = net.pick(A, q), net.pick(B_, q)
                x_ = q["x"] / s
                Lm = q["lam"] * s**2
                rc.append(
                    torch.stack(
                        [
                            (net.nll(a * u * v, b_ * u * v * v, x_, Lm) - net.nll(a * 0, b_ * 0, x_, Lm))[k]
                            for u in (0.3, 0.45, 0.6, 0.75, 0.9)
                            for v in (0.75, 0.85)
                        ],
                        1,
                    )
                )
        r, du, rc = torch.cat(r), torch.cat(du), torch.cat(rc)
        best = rc.mean(0).argmin()
        z = r[:, 1]
        return dict(
            net=round(-r[:, 0].mean().item(), 3),
            classic=round(-rc[:, best].mean().item(), 3),
            by_dur=[
                (round(-r[du == d, 0].mean().item(), 2), round(-rc[du == d, best].mean().item(), 2))
                for d in range(len(net.DUR))
            ],
            sd=round(z.std().item(), 3),
            mad=round(1.4826 * z.abs().median().item(), 3),
            bias=round(z.mean().item(), 3),
        )

    log = [dict(evaluate(ema), step=0)]
    print(json.dumps(log[-1]), flush=True)
    ts = time.time()
    T = minutes * 60
    st, nxt = 0, 0.2 * T
    while True:
        p = (time.time() - ts) / T
        if p >= 1:
            break
        lr = c["lr"] * min(1, (st + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr
        i = tr[torch.randint(0, len(tr), (c["bs"],), device=dv)]
        l, a, b, x_, q = net.loss(run, full(f[i], h[i]), x[i], c["K"], None, dv == "cuda", c["cmax"], 0.2)
        l = l[q["ok"]]
        Q = torch.where(l < 4, l, 4 + torch.log1p((l - 4).clamp(min=0))).mean()
        opt.zero_grad(set_to_none=True)
        Q.backward()
        gn = torch.nn.utils.clip_grad_norm_(N.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        st += 1
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(N.parameters()), 1 - min(0.999, st / (st + 100))
            )
        if time.time() - ts > nxt:
            nxt += 0.2 * T
            log.append(dict(evaluate(ema), step=st, min=round((time.time() - ts) / 60, 1)))
            print(json.dumps(log[-1]), flush=True)
    log.append(dict(evaluate(ema), step=st, final=True))
    print(json.dumps(log[-1]), flush=True)
    os.makedirs(f"{V}/models", exist_ok=True)
    torch.save(dict(sd=ema.state_dict(), cfg=c, dur=net.DUR, log=log), f"{V}/models/{tag}_{fold}.pt")
    return log


def network(path):
    import torch, net9 as net

    c = torch.load(path, map_location="cpu", weights_only=False)
    m = net.Net(ch=c["cfg"]["ch"], tl=c["cfg"]["tl"], H=c["cfg"]["H"])
    m.load_state_dict(c["sd"])
    return m.eval()


def matched(F, window):
    """the running-median filter of src/classic.py, with the nine durations: net9 sets them"""
    import net9, classic  # noqa: F401

    return classic.matched(F, window)


def link_networks(V):
    """both networks in the storage folder of a local run: a star is searched by the network of the other half"""
    os.makedirs(f"{V}/models", exist_ok=True)
    for f in (0, 1):
        if not os.path.exists(f"{V}/models/large_{f}.pt"):
            os.symlink(os.path.abspath(f"data/models/large_{f}.pt"), f"{V}/models/large_{f}.pt")


def mask(F0):
    """True where fewer than 40% of the data of the window exist. (light curve, duration, bin)"""
    import torch, net9 as net

    ok = torch.isfinite(F0).float()
    c = torch.nn.functional.pad(ok.cumsum(1), (1, 0))
    n = F0.shape[1]
    i = torch.arange(n, device=F0.device)
    return torch.stack(
        [(c[:, (i + w - w // 2).clamp(max=n)] - c[:, (i - w // 2).clamp(min=0)]) < 0.4 * w for w in net.DUR],
        1,
    )


def ab(m, F, X, amp):
    """a, b in units of the white noise s of each light curve; s"""
    import torch, net9 as net

    with torch.no_grad():
        u, s = net.inputs(F, X)
        with torch.autocast(F.device.type, dtype=torch.bfloat16, enabled=amp):
            a, b = m(u)
        k = mask(F[:, 0])
        return (
            a.float().masked_fill(k, 0).nan_to_num(0, 0, 0),
            b.float().masked_fill(k, 0).nan_to_num(0, 0, 0),
            s[:, 0],
        )


def inference_batches(m, f, h, x, dv):
    """Use the survey batch size, padding and stored precision for any number of stars."""
    import torch

    bs = 64
    for k in range(0, len(f), bs):
        F = full(torch.from_numpy(f[k : k + bs]).to(dv), torch.from_numpy(h[k : k + bs]).to(dv))
        X = torch.from_numpy(x[k : k + bs]).to(dv)
        r = len(F)
        if r < bs:
            F, X = (
                torch.cat([F, F[:1].expand(bs - r, -1, -1)]),
                torch.cat([X, X[:1].expand(bs - r, -1, -1)]),
            )
        a, b, s = ab(m, F, X, dv == "cuda")
        yield r, F, X, a.half(), b.half(), s


def infer(V, ids, tag, fold):
    """network on whole shards. Writes a, b (float16, units of the white noise), the noise, and the strongest dip of a plain box filter"""
    import torch, concurrent.futures as cf

    dv = "cuda" if torch.cuda.is_available() else "cpu"
    m = network(f"{V}/models/{tag}_{1 - fold}.pt").to(dv)
    if dv == "cuda":
        m = torch.compile(m)
    os.makedirs(f"{V}/ab", exist_ok=True)
    rd, wr = cf.ThreadPoolExecutor(3), cf.ThreadPoolExecutor(4)
    ids = [i for i in ids if not os.path.exists(f"{V}/ab/{i:04d}.npz")]
    fut, W, n = [], [], 0
    t = time.time()
    it = iter(ids)
    for _ in range(4):
        i = next(it, None)
        if i is not None:
            fut.append((i, rd.submit(load, V, i)))
    while fut:
        i, q = fut.pop(0)
        f, h, x = q.result()
        j = next(it, None)
        if j is not None:
            fut.append((j, rd.submit(load, V, j)))
        O = []
        for r, F, _, a, b, s in inference_batches(m, f, h, x, dv):
            with torch.no_grad():
                c, d, _ = matched(F, 433)
                z = (c / (d + 1e-6).sqrt()).masked_fill(mask(F[:, 0]), 0).nan_to_num(0, 0, 0)
                v, w = z.flatten(1).max(1)
                dep = torch.gather((c / (d + 1e-6)).flatten(1), 1, w[:, None])[:, 0] * s
            O.append([y[:r].cpu().numpy() for y in (a, b, s, v, w, dep)])
        O = [np.concatenate(y) for y in zip(*O)]
        n += len(f)
        W.append(
            wr.submit(np.savez, f"{V}/ab/{i:04d}.npz", a=O[0], b=O[1], s=O[2], cz=O[3], cw=O[4], cd=O[5])
        )
        while len(W) > 6:
            W.pop(0).result()
    [w.result() for w in W]
    print(n, "light curves", round(time.time() - t), "s", flush=True)
    return n


def order(tic, nsec, n, L=72):
    g = np.random.default_rng([int(tic), 71])
    k = int(np.ceil(n / L))
    o = []
    for _ in range(nsec):
        b = [np.arange(j * L, min((j + 1) * L, n)) for j in range(k)]
        o.append(np.concatenate([b[j] for j in g.permutation(k)]))
    return np.stack(o)


def search(V, i, star, scr=False, thr=6.0, out="res"):
    """period search and single events of every star of a shard. star: DataFrame indexed by tic with RADIUS, TEFF, LOGG"""
    import fold2, grid

    o = f"{V}/{out}/{i:04d}"
    if os.path.exists(o + ".e.parquet"):
        return i, 0, 0
    os.makedirs(f"{V}/{out}", exist_ok=True)
    z = np.load(f"{V}/ab/{i:04d}.npz")
    a, b, s = z["a"], z["b"], z["s"].astype(float)
    M = pd.read_parquet(f"{V}/lc/{i:04d}.parquet")
    P, E = [], []
    t = time.time()
    for tic, g in M.groupby("tic").indices.items():
        g = g[np.argsort(M.t0.values[g])]
        q = star.loc[tic]
        S = s[g][:, None, None]
        A, B_ = (a[g] / S).astype(np.float32), (b[g] / S**2).astype(np.float32)
        t0 = M.t0.values[g].astype(float)
        if scr:
            k = order(tic, len(g), A.shape[2])
            A = np.stack([A[j][:, k[j]] for j in range(len(g))])
            B_ = np.stack([B_[j][:, k[j]] for j in range(len(g))])
        t1 = time.time()
        p, ev, _ = fold2.find(A, B_, t0, grid.mass(q.RADIUS, q.TEFF, q.LOGG), float(q.RADIUS), thr=thr)
        t2 = time.time() - t1
        for r, x in enumerate(p if len(p) else [None]):
            P.append(
                dict(
                    tic=tic,
                    nsec=len(g),
                    rank=r,
                    sec=t2,
                    **(
                        dict(S=0.0)
                        if x is None
                        else dict(
                            S=x[0],
                            P=x[1],
                            ep=x[2] + t0.min(),
                            d=int(x[3]),
                            dep=x[4],
                            nt=int(x[5]),
                            share=x[6],
                            rm=x[7],
                            Sl=x[8],
                            chi=x[9],
                        )
                    ),
                )
            )
        if not scr:
            w = M.iloc[g]
            sec, cam, ccd = w.sector.values, w.cam.values, w.ccd.values
            for r, (j, k, d, zz, dep) in enumerate(ev):
                if zz >= 3.5 or r % 3 == 0:
                    E.append((tic, sec[j], cam[j], ccd[j], t0[j] + k * fold2.DT, d, zz, dep, "net"))
            for j, y in enumerate(g):
                d, k = divmod(int(z["cw"][y]), A.shape[2])
                E.append(
                    (
                        tic,
                        sec[j],
                        cam[j],
                        ccd[j],
                        t0[j] + k * fold2.DT,
                        d,
                        float(z["cz"][y]),
                        float(z["cd"][y]),
                        "box",
                    )
                )
    pd.DataFrame(P).to_parquet(o + ".p.parquet")
    pd.DataFrame(E, columns=["tic", "sector", "cam", "ccd", "t", "d", "S", "dep", "kind"]).to_parquet(
        o + ".e.parquet"
    )
    return i, len(P), time.time() - t
