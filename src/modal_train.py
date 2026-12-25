"""Train the network on Modal. Two models, each trained on half of the stars, so that every star is searched by the model that never saw it."""

import modal

app = modal.App("planet-finder-train")
vol = modal.Volume.from_name("planet-finder", create_if_missing=True)
img = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "torch", "pandas", "pyarrow")
    .add_local_file("src/net.py", "/root/net.py")
    .add_local_file("src/classic.py", "/root/classic.py")
)


def load(fold):
    import numpy as np, pandas as pd

    return (
        np.load(f"/v/pack/F{fold}.npy"),
        np.load(f"/v/pack/X{fold}.npy"),
        pd.read_parquet(f"/v/pack/M{fold}.parquet"),
    )


@app.function(
    image=img, volumes={"/v": vol}, gpu="A10", cpu=4.0, memory=20000, timeout=4 * 3600, max_containers=3
)
def train(fold, minutes, tag, over={}):
    import torch, numpy as np, time, net, classic, json, math, os

    c = dict(bs=64, K=10, lr=1.2e-3, cmax=12.0, tl=4, H=24, ch=(48, 64, 96, 128, 192), wd=0.01)
    c.update(over)
    t0 = time.time()
    dv = "cuda"
    torch.manual_seed(fold)
    torch.backends.cuda.matmul.allow_tf32 = True
    F, X, M = load(fold)
    va = ((M.tic // 2) % 25 == 0).values
    print("loaded", F.shape, time.time() - t0, flush=True)
    tr = np.where(~va)[0]
    vi = np.where(va)[0]
    vi = vi[np.random.default_rng(0).permutation(len(vi))[:3072]]
    F = torch.tensor(F).to(dv)
    X = torch.tensor(X).to(dv)
    tr = torch.tensor(tr, device=dv)
    vi = torch.tensor(vi, device=dv)
    N = net.Net(ch=c["ch"], tl=c["tl"], H=c["H"]).to(dv)
    ema = net.Net(ch=c["ch"], tl=c["tl"], H=c["H"]).to(dv)
    ema.load_state_dict(N.state_dict())
    opt = torch.optim.AdamW(N.parameters(), lr=c["lr"], weight_decay=c["wd"], betas=(0.9, 0.98), fused=True)
    run = torch.compile(N)

    def evaluate(m):
        r = []
        rc = []
        for j in range(0, len(vi), 64):
            g = torch.Generator(dv).manual_seed(j)
            f, x = F[vi[j : j + 64]].float(), X[vi[j : j + 64]]
            with torch.no_grad():
                l, a, b, x_, q = net.loss(m, f, x, 6, g, True)
                k = q["ok"]
                r.append(
                    torch.stack([l[k], ((a - b * x_) / b.sqrt())[k], b[k], (b / q["lam"] / 1)[k] * 0], 1)
                )
                g = torch.Generator(dv).manual_seed(j)
                y, q = net.inject(f, 6, g)
                A, B, s = classic.matched(y, 217)
                a, b = net.pick(A, q), net.pick(B, q)
                x_ = q["x"] / s
                L = q["lam"] * s**2
                rc.append(
                    torch.stack(
                        [
                            (net.nll(a * u * h, b * u * h * h, x_, L) - net.nll(a * 0, b * 0, x_, L))[k]
                            for u in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
                            for h in (0.7, 0.75, 0.8, 0.85)
                        ],
                        1,
                    )
                )
        r = torch.cat(r)
        rc = torch.cat(rc).mean(0)
        z = r[:, 1]
        return dict(
            net=round(-r[:, 0].mean().item(), 4),
            classic=round(-rc.min().item(), 4),
            sd=round(z.std().item(), 3),
            mad=round(1.4826 * z.abs().median().item(), 3),
            bias=round(z.mean().item(), 3),
        )

    ts = time.time()
    T = minutes * 60
    st = 0
    log = []
    nxt = 60
    acc = 0
    while True:
        p = (time.time() - ts) / T
        if p >= 1:
            break
        lr = c["lr"] * min(1, st / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr
        i = tr[torch.randint(0, len(tr), (c["bs"],), device=dv)]
        l, a, b, x_, q = net.loss(
            run,
            F[i].float(),
            X[i],
            c["K"],
            None,
            True,
        )
        l = l[q["ok"]]
        L = torch.where(l < 4, l, 4 + torch.log1p((l - 4).clamp(min=0))).mean()
        opt.zero_grad(set_to_none=True)
        L.backward()
        gn = torch.nn.utils.clip_grad_norm_(N.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        st += 1
        d = min(0.999, st / (st + 100))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(N.parameters()), 1 - d)
        if time.time() - ts > nxt:
            nxt += max(60, T / 15)
            e = evaluate(ema)
            e.update(step=st, min=round((time.time() - ts) / 60, 1), train=round(-L.item(), 3))
            log.append(e)
            print(json.dumps(e), flush=True)
    e = evaluate(ema)
    e.update(step=st, final=True)
    print(json.dumps(e), flush=True)
    log.append(e)
    os.makedirs("/v/models", exist_ok=True)
    torch.save(dict(sd=ema.state_dict(), cfg=c, log=log), f"/v/models/{tag}_{fold}.pt")
    vol.commit()
    return log


@app.local_entrypoint()
def main(minutes: float = 10, tag: str = "pilot", folds: str = "0", over: str = "{}"):
    import json

    for r in train.starmap([(int(f), minutes, tag, json.loads(over)) for f in folds.split(",")]):
        print(json.dumps(r[-1]))
