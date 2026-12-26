"""Search one star, from nothing: download its TESS light curves, run the network and the two classical methods, print the best periods.

usage: python src/search_star.py TIC [--plot out.png] [--methods net,med,gp]"""

import argparse, concurrent.futures as cf, numpy as np, pandas as pd, requests
import crowded, fold, lc, pipeline as pl, stars

BUCKET = "https://stpubdata.s3.us-east-1.amazonaws.com/"


CLOCK = {}  # star -> true time of every bin, filled by download()


def download(tic, P=None):
    """10-minute light curves of the star: brightness (sectors, 3, bins), other channels (sectors, 5, bins), start times, sectors.
    With P, the transits of the other signals of the star are left out."""
    if stars.LARGE:  # already read by src/large, which keeps sectors 97 and 98 whole
        z = np.load(f"{stars.FOLDER}ruleout/out/ab_{tic}.npz")
        CLOCK[tic] = z["clock"]
        F = (
            z["F"]
            if P is None
            else crowded.evidence(tic, P, *(z[k] for k in ("A", "B", "F", "t0", "sec")))[2]
        )
        return F, z["X"], z["t0"], z["sec"]
    d = pd.read_parquet(stars.TODO)
    d = d[d.tic == tic].sort_values("sector")
    if not len(d):
        raise SystemExit(f"TIC {tic} is not among the 57,276 red dwarfs of this project.")

    def one(key):
        r = requests.get(BUCKET + key, timeout=120)
        r.raise_for_status()
        return lc.grid(r.content)

    with cf.ThreadPoolExecutor(8) as ex:
        r = [(s, g) for s, g in zip(d.sector, ex.map(one, d.key)) if g is not None]
    if not r:
        raise SystemExit(f"TIC {tic} has no usable light curves after quality filtering.")
    CLOCK[tic] = np.array([np.polyval(m["cf"], np.arange(lc.NB)) for _, (_, m) in r])
    f, x = zip(*(lc.split(g) for _, (g, _) in r))
    # stored as in the training set: half precision
    return (
        np.array(f).astype(np.float16).astype(np.float32),
        np.array(x).astype(np.float16).astype(np.float32),
        np.array([m["t0"] for _, (_, m) in r]),
        np.array([s for s, _ in r]),
    )


def search(tic, F, X, t0, methods=("net", "med", "gp")):
    s = pd.read_parquet(stars.TARGETS).set_index("tic").loc[tic]
    R = float(s.RADIUS)
    M = stars.mass(s)
    out = []
    for m in methods:
        if m == "net":  # the network that never saw this star
            A, B = pl.ab_net(pl.load_net(f"data/models/final_{1 - tic % 2}.pt"), F, X)
        else:
            A, B = {"med": pl.ab_med, "gp": pl.ab_gp}[m](F)
        for k, p in enumerate(pl.find(A, B, F, t0, M, R)[0]):
            out.append(
                dict(
                    method=m,
                    rank=k + 1,
                    score=p[0],
                    period_d=p[1],
                    transit_btjd=p[2] + t0.min(),
                    hours=fold.DUR[int(p[3])] / 6,
                    depth_ppm=p[4] * 1e6,
                    transits=int(p[5]),
                )
            )
    return pd.DataFrame(out)


def plot(tic, F, t0, p, path):
    import matplotlib.pyplot as plt, sheet

    D = p.hours / 24
    T, Y, W, _ = sheet.folded(F, t0, p.period_d, p.transit_btjd, D)
    h, y, e = sheet.binned(T, Y, W, np.linspace(-2.25 * D, 2.25 * D, 16))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.axhline(0, color="#999999", lw=1)
    ax.errorbar(h * 24, y * 100, e * 100, fmt="o", color=sheet.BL, ms=5)
    ax.set(
        title=f"TIC {tic}, {p.period_d:.4f} days", xlabel="hours from mid-transit", ylabel="brightness (%)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("tic", type=int)
    a.add_argument("--plot")
    a.add_argument("--methods", default="net,med,gp", help="Comma-separated subset of net,med,gp")
    args = a.parse_args()
    if stars.LARGE:
        a.error("Unset SEARCH to search a red dwarf. For FGK stars follow src/large/README.md.")
    methods = [method.strip() for method in args.methods.split(",")]
    if any(method not in ("net", "med", "gp") for method in methods):
        a.error("--methods must be a comma-separated subset of net,med,gp")
    F, X, t0, sectors = download(args.tic)
    print(f"TIC {args.tic}: {len(F)} light curves, sectors {', '.join(map(str, sectors))}")
    r = search(args.tic, F, X, t0, methods)
    print(
        r.round({"score": 1, "period_d": 5, "transit_btjd": 3, "hours": 1, "depth_ppm": 0}).to_string(
            index=False
        )
    )
    if args.plot and len(r):
        plot(args.tic, F, t0, r.iloc[0], args.plot)
