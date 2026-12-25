"""The two figures of the README, from the tables in data/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import score

BLUE, DARK, LIGHT, INK, SOFT = "#257de0", "#9a9a94", "#d6d6d1", "#191919", "#666666"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bfbfbf",
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.labelcolor": SOFT,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
    }
)
SIZES = [0.7, 1, 1.4, 2, 2.8, 4]


def recovery():
    """share of the injected planets found at 5% false alarms, by planet radius: one row per radius range, one column per method"""
    T = pd.read_parquet("data/tce.parquet")
    d = pd.concat([pd.read_parquet(f"data/final_{m}.parquet") for m in ("net", "classic")])
    d = d[d.inj >= 0].copy()
    d["S"] = d.S.fillna(0)
    d = d[d.tic.isin(set.intersection(*[set(g.tic) for _, g in d.groupby("method")]))]
    o = score.table(d, T)
    rp = d[d.inj == 1].drop_duplicates("tic").set_index("tic").rp
    h = pd.DataFrame({m: s > n.quantile(0.95) for m, (n, s) in o.items()})
    return h.groupby(pd.cut(rp.reindex(h.index), SIZES), observed=True).mean(), h.mean()


def figure_recovery(path):
    t, _ = recovery()
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for j, (m, name, c) in enumerate(
        (("net", "Network", BLUE), ("gp", "Gaussian process", DARK), ("med", "Running median", LIGHT))
    ):
        x = np.arange(len(t)) + (j - 1) * 0.27
        ax.bar(x, t[m] * 100, 0.25, color=c, label=name)
        for a, v in zip(x, t[m]):
            ax.text(
                a,
                v * 100 + 1.2,
                f"{v * 100:.0f}",
                ha="center",
                color=INK,
                weight="bold" if j == 0 else "normal",
            )
    ax.set_xticks(range(len(t)), [f"{a:g} to {b:g}" for a, b in zip(SIZES, SIZES[1:])])
    ax.set(xlabel="planet radius (Earth radii)", title="Injected planets found at 5% false alarms (%)")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def figure_candidates(path):
    d = pd.read_parquet("data/folds.parquet")
    c = pd.read_csv("results/candidates_22.csv")
    c = c[c.status == "reported in no source checked"]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.2))
    for ax, x in zip(axes.flat, c.itertuples()):
        g = d[(d.tic == x.tic) & (abs(d.P / x.period_d - 1) < 0.001)]
        ax.axhline(0, color="#bfbfbf", lw=1)
        for s, col in (("search", "#4d4d4d"), ("unseen", BLUE)):
            q = g[g.set == s]
            ax.errorbar(q.h, q.ppm / 1e4, q.err / 1e4, fmt="o", ms=4, lw=1.1, color=col)
        ax.set_title(f"TIC {x.tic}, {x.period_d:.3f} d", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("hours from mid-transit")
    for ax in axes[:, 0]:
        ax.set_ylabel("brightness (%)")
    k = [plt.Line2D([], [], marker="o", ls="", color=a) for a in ("#4d4d4d", BLUE)]
    fig.legend(
        k, ["data used by the search", "data the search never read"], loc="upper left", ncols=2, frameon=False
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    figure_recovery("docs/recovery.png")
    figure_candidates("docs/candidates.png")
