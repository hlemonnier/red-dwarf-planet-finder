"""Figure: the curved path of a star that something unseen pulls, and which companions explain it. usage: pull.py TIC"""

import sys
import archives, hidden, paths
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"


def path(star, gap=0.12):
    """offsets from a straight path for each season of observation: measured, their errors, and those of the best constant pull"""
    t, s, c, f, w, e = star.S
    X = np.array([s, c, f, s * t, c * t]).T
    Z = np.column_stack([X, s * t**2 / 2, c * t**2 / 2])
    solve = lambda A, y: np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]
    curve = Z[:, 5:] @ solve(Z, star.y)[5:]
    curve = curve - X @ solve(X, curve)
    rows = []
    order = np.argsort(t)
    for k in np.split(order, np.flatnonzero(np.diff(t[order]) > gap) + 1):
        if len(k) < 5:
            continue
        A = X[k][:, :2]
        C = np.linalg.inv((A.T / e[k] ** 2) @ A)
        rows.append(
            (t[k].mean(), *solve_at(A, star.y[k], e[k]), *np.sqrt(np.diag(C)), *solve_at(A, curve[k], e[k]))
        )
    return np.array(rows).T


def solve_at(A, y, e):
    return np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]


if __name__ == "__main__":
    tic = int(sys.argv[1])
    S = pd.read_parquet(paths.SIGNALS).drop_duplicates("tic").set_index("tic")
    k = archives.sources()
    k = k[(k.role == "target") & (k.tic == tic)].iloc[0]
    star = hidden.Star(k, float(S.RADIUS[tic]))
    t, *d = path(star)
    plt.rcParams.update(
        {"font.size": 9, "axes.edgecolor": "#c3c2b7", "text.color": INK, "axes.labelcolor": MUTED}
    )
    plt.rcParams.update({"xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for a, i, name in ((ax[0], 0, "East"), (ax[1], 1, "North")):
        a.axhline(0, color=GRID, lw=1, zorder=0)
        a.plot(2017.5 + t, d[4 + i], color=BLUE, lw=2, label="constant pull")
        a.errorbar(
            2017.5 + t,
            d[i],
            d[2 + i],
            fmt="o",
            ms=5,
            color=INK,
            elinewidth=1,
            label="Gaia, one point per season",
        )
        a.set(title=f"{name} of a straight path", xlabel="Year", ylim=(-0.32, 0.32))
        a.title.set_size(9.5)
    ax[0].set_ylabel("Offset (thousandths of an arcsecond)")
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    p = pd.read_parquet(f"{paths.WORK}out/puller_{tic}.parquet")
    q = p.pivot(index="jupiters", columns="au", values="p")
    q = q / q.to_numpy().sum()
    m = ax[2].pcolormesh(q.columns, q.index, np.sqrt(q), cmap="Blues", shading="nearest")
    m.set_edgecolor("face")
    ax[2].set(
        xscale="log",
        yscale="log",
        title="What pulls, if it is not a star",
        xlabel="Distance from the star (au)",
    )
    ax[2].set_ylabel("Mass (Jupiters)")
    ax[2].title.set_size(9.5)
    ax[2].set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax[2].set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    ax[2].minorticks_off()
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{paths.RESULTS}pull.png", dpi=200)
