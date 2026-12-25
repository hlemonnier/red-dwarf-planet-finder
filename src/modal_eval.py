"""Injection test on Modal: planets put into real light curves of stars the network never saw; every method searches them blind."""

import modal

app = modal.App("planet-finder-eval")
vol = modal.Volume.from_name("planet-finder")
img = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy", "pandas", "pyarrow", "numba", "scipy", "batman-package")
    .env({"OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
)
for f in ("net", "classic", "gp", "fold", "pipeline"):
    img = img.add_local_file(f"src/{f}.py", f"/root/{f}.py")
img = img.add_local_file("data/targets.parquet", "/root/targets.parquet")


@app.function(
    image=img, volumes={"/v": vol}, cpu=1.0, memory=2500, max_containers=90, timeout=3000, retries=1
)
def job(fd, tics, tag, methods, seed, inject):
    """fd: half the stars belong to; the network used was trained on the other half"""
    import numpy as np, pandas as pd, torch, pipeline as pl, time

    torch.set_num_threads(1)
    vol.reload()
    S = pd.read_parquet("/root/targets.parquet").set_index("tic")
    M = pd.read_parquet(f"/v/pack/M{fd}.parquet")
    Fm = np.load(f"/v/pack/F{fd}.npy", mmap_mode="r")
    Xm = np.load(f"/v/pack/X{fd}.npy", mmap_mode="r")
    mod = pl.load_net(f"/v/models/{tag}_{1 - fd}.pt") if "net" in methods else None
    g = M.groupby("tic").indices
    out = []

    def star(tic):
        i = np.sort(g[tic])
        F = np.array(Fm[i], np.float32)
        X = np.array(Xm[i]).astype(np.float32)
        t0 = M.t0.values[i].astype(float)
        R = float(S.RADIUS[tic])
        Ms = float(np.clip(R * 1.0, 0.09, 0.65))
        rng = np.random.default_rng([seed, tic])
        inf = dict(tic=tic, nsec=len(i), R=R)
        for w in (0, 1) if inject else (0,):
            G = F
            if w:
                P = float(np.exp(rng.uniform(np.log(0.6), np.log(25))))
                rp = float(np.exp(rng.uniform(np.log(0.7), np.log(4.0))))
                b = float(rng.uniform(0, 0.85))
                ep = float(rng.uniform(0, P))
                G, dep = pl.planet(F, t0, P, ep, rp, b, Ms, R)
                inf.update(P=P, rp=rp, b=b, ep=ep, dep=dep)
            for m in methods:
                t = time.time()
                A, B = {
                    "net": lambda: pl.ab_net(mod, G, X),
                    "med": lambda: pl.ab_med(G),
                    "gp": lambda: pl.ab_gp(G),
                }[m]()
                t1 = time.time()
                p, sg = pl.find(A, B, G, t0, Ms, R)
                if len(p) == 0:
                    out.append(dict(inf, inj=w, method=m, rank=0, S=0.0, Pf=0.0, nsg=len(sg)))
                for r, x in enumerate(p):
                    out.append(
                        dict(
                            inf,
                            inj=w,
                            method=m,
                            rank=r,
                            S=x[0],
                            Pf=x[1],
                            epf=x[2],
                            d=int(x[3]),
                            depf=x[4],
                            nt=int(x[5]),
                            share=x[6],
                            rm=x[7],
                            Sl=x[8],
                            chi=x[9],
                            nsg=len(sg),
                            tab=t1 - t,
                            tse=time.time() - t1,
                        )
                    )

    for tic in tics:
        try:
            star(tic)
        except Exception:
            import traceback

            print(tic, traceback.format_exc()[-900:], flush=True)
            out.append(dict(tic=tic, inj=-1, method="error"))
    return out


@app.local_entrypoint()
def main(
    n: int = 40,
    only: str = "",
    inject: int = 1,
    tag: str = "pilot",
    folds: str = "1",
    methods: str = "net,med,gp",
    seed: int = 1,
    per: int = 10,
    minsec: int = 2,
    out: str = "data/eval_pilot.parquet",
):
    import pandas as pd, numpy as np

    S = pd.read_parquet("data/targets.parquet")
    J = []
    for f in folds.split(","):
        f = int(f)
        c = S[(S.tic % 2 == f) & (S.nsec >= minsec) & (S.nsec <= 12)].tic.values
        c = np.random.default_rng(seed).permutation(np.sort(c))
        used = set(pd.read_parquet("data/eval_pilot.parquet").tic) if seed != 1 else set()
        c = (
            np.array([x for x in c if x not in used])[:n]
            if not only
            else [int(x) for x in open(only).read().split() if int(x) % 2 == f]
        )
        J += [
            (f, [int(x) for x in c[i : i + per]], tag, methods.split(","), seed, bool(inject))
            for i in range(0, len(c), per)
        ]
    r = []
    for x in job.starmap(J, order_outputs=False, return_exceptions=True):
        if isinstance(x, Exception):
            print("failed", repr(x)[:300])
            continue
        r += x
    d = pd.DataFrame(r)
    d.to_parquet(out)
    print(len(d), d.tic.nunique())
