"""Blind search of every star, each one with the network trained on the other half of the stars."""

import modal

app = modal.App("planet-finder-search")
vol = modal.Volume.from_name("planet-finder")
img = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy", "pandas", "pyarrow", "numba", "scipy", "batman-package")
    .env({"OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
)
for f in ("net", "classic", "gp", "fold", "pipeline", "scramble"):
    img = img.add_local_file(f"src/{f}.py", f"/root/{f}.py")
img = img.add_local_file("data/targets.parquet", "/root/targets.parquet")


@app.function(
    image=img, volumes={"/v": vol}, cpu=1.0, memory=3000, max_containers=90, timeout=3400, retries=2
)
def job(fd, tics, tag, scr=False):
    import scramble, numpy as np, pandas as pd, torch, pipeline as pl, traceback, time

    torch.set_num_threads(1)
    S = pd.read_parquet("/root/targets.parquet").set_index("tic")
    M = pd.read_parquet(f"/v/pack/M{fd}.parquet")
    Fm = np.load(f"/v/pack/F{fd}.npy", mmap_mode="r")
    Xm = np.load(f"/v/pack/X{fd}.npy", mmap_mode="r")
    mod = pl.load_net(f"/v/models/{tag}_{1 - fd}.pt")
    g = M.groupby("tic").indices
    P, E = [], []
    for tic in tics:
        try:
            t = time.time()
            i = np.sort(g[tic])
            F = np.array(Fm[i], np.float32)
            X = np.array(Xm[i]).astype(np.float32)
            t0 = M.t0.values[i].astype(float)
            R = float(S.RADIUS[tic])
            Ms = float(np.clip(R, 0.09, 0.65))
            A, B = pl.ab_net(mod, F, X)
            if scr:
                A, B = pl.clean(A, B, F)
                o = scramble.order(tic, len(F), F.shape[2])
                A, B = scramble.apply(A, o), scramble.apply(B, o)
                F = scramble.apply(F, o)
            p, sg = pl.find(A, B, F, t0, Ms, R)
            P += [
                dict(
                    tic=tic,
                    nsec=len(i),
                    rank=r,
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
                    sec=time.time() - t,
                )
                for r, x in enumerate(p)
            ] or [dict(tic=tic, nsec=len(i), rank=0, S=0.0)]
            E += [
                dict(
                    tic=tic,
                    sector=int(M.sector.values[i[s]]),
                    t=float(t0[s] + b * pl.fold.DT),
                    d=d,
                    S=float(q),
                    dep=float(z),
                )
                for s, b, d, q, z in sg
            ]
            # strongest isolated events, kept for a later search of long-period planets
            A, B = pl.clean(A, B, F)
            Q = A / np.sqrt(B + 1e-6) * (B > 0)
            m = Q.max(1)
            for s in range(len(i)):
                b = int(m[s].argmax())
                d = int(Q[s, :, b].argmax())
                E.append(
                    dict(
                        tic=tic,
                        sector=int(M.sector.values[i[s]]),
                        t=float(t0[s] + b * pl.fold.DT),
                        d=d,
                        S=float(m[s, b]),
                        dep=float(A[s, d, b] / max(B[s, d, b], 1e-9)),
                        kind="max",
                    )
                )
        except Exception:
            print(tic, traceback.format_exc()[-600:], flush=True)
            P.append(dict(tic=tic, rank=-1, S=-1.0))
    return P, E


@app.local_entrypoint()
def main(
    tag: str = "final",
    folds: str = "0,1",
    n: int = 0,
    per: float = 60,
    out: str = "data/search",
    scr: bool = False,
):
    import pandas as pd, numpy as np

    S = pd.read_parquet("data/targets.parquet")
    J = []
    for f in map(int, folds.split(",")):
        c = S[S.tic % 2 == f].sort_values("tic")
        c = c.sample(n, random_state=0).sort_values("tic") if n else c
        w = np.cumsum(2 + c.nsec.values) // (per * 4)
        J += [(f, [int(x) for x in g], tag, scr) for _, g in c.tic.groupby(w)]
    print(len(J), "jobs", flush=True)
    P, E = [], []
    for k, x in enumerate(job.starmap(J, order_outputs=False, return_exceptions=True)):
        if isinstance(x, Exception):
            print("failed", repr(x)[:300], flush=True)
            continue
        P += x[0]
        E += x[1]
        if k % 100 == 0:
            pd.DataFrame(P).to_parquet(out + "_peaks.parquet")
            print(k, len(P), flush=True)
    pd.DataFrame(P).to_parquet(out + "_peaks.parquet")
    pd.DataFrame(E).to_parquet(out + "_events.parquet")
    print("stars", pd.DataFrame(P).tic.nunique())
