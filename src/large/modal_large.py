"""Light curves, training and network of the search around Sun-like stars, on Modal. Nothing here runs the period search: see local.py.

usage: modal run src/large/modal_large.py --stage build|train|infer"""

import modal

app = modal.App("planet-finder-large")
vol = modal.Volume.from_name("planet-finder-large", create_if_missing=True)
SRC = [f"src/large/{f}.py" for f in ("stages", "lcfast", "fold2", "net9", "grid")]
SRC += ["src/net.py", "src/classic.py"]
RED = "data/models/"  # the networks of the red dwarfs, where the training starts


def withsrc(i):
    for f in SRC:
        i = i.add_local_file(f, "/root/" + f.split("/")[-1])
    return i


base = modal.Image.debian_slim(python_version="3.12")
cpuimg = withsrc(base.pip_install("numpy", "pandas", "pyarrow", "numba"))
gpuimg = withsrc(base.pip_install("torch", "numpy", "pandas", "pyarrow", "numba"))
for f in ("final_0.pt", "final_1.pt"):
    gpuimg = gpuimg.add_local_file(RED + f, "/root/" + f)


@app.function(
    image=cpuimg, volumes={"/v": vol}, cpu=0.5, memory=1500, max_containers=60, timeout=1200, retries=2
)
def build(i, rows):
    import stages

    r = stages.build("/v", i, rows)
    vol.commit()
    return r


@app.function(image=gpuimg, volumes={"/v": vol}, gpu="A10", cpu=2.0, memory=18000, timeout=5400)
def train(fold, minutes, ids, tag):
    import stages

    r = stages.train("/v", fold, minutes, ids, tag, f"/root/final_{fold}.pt")
    vol.commit()
    return r[-1]


@app.function(image=gpuimg, volumes={"/v": vol}, gpu="A10", cpu=2.0, memory=8000, timeout=5400)
def infer(ids, tag, fold):
    import stages

    n = stages.infer("/v", ids, tag, fold)
    vol.commit()
    return n


@app.local_entrypoint()
def main(stage: str, tag: str = "large", minutes: float = 25, ntr: int = 75):
    import sys, numpy as np, pandas as pd

    sys.path.insert(0, "src/large")
    import paths, stages

    d = stages.shards(pd.read_parquet(paths.LIGHT_CURVES), pd.read_parquet(paths.STARS))
    fo = d.groupby("shard").fold.first()
    if stage == "build":
        J = [(int(i), list(zip(g.tic.tolist(), g.sector.tolist(), g.key))) for i, g in d.groupby("shard")]
        ok = tot = bad = 0
        for r in build.starmap(J, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                bad += 1
                print("failed", repr(r)[:200], flush=True)
                continue
            ok += max(r[1], 0)
            tot += r[2]
        print("light curves", ok, "of", tot, "failed shards", bad)
    if stage == "train":
        rng = np.random.default_rng(1)
        pick = lambda f: sorted(int(x) for x in rng.choice(fo.index[fo == f], ntr, replace=False))
        for r in train.starmap([(f, minutes, pick(f), tag) for f in (0, 1)]):
            print(r)
    if stage == "infer":
        print(list(infer.starmap([([int(x) for x in fo.index[fo == f]], tag, f) for f in (0, 1)])))
