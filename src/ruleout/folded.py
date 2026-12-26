"""Folded transits of the signals: the light curves that the search read, those it never read, and the fitted planet."""

import paths
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import figures as style, fit, fold, search_star, sheet, stars, timing, unseen

# star, and the start of its period where it has several signals
ORDER = "155565608 34518642 27305542 220473814 96202086 92350382 257433294 257484286 239585318"
if stars.LARGE:  # survivors, then rejected signals, then those that others had posted
    ORDER = "408248459 806647328_5.8 178807399 263971927 610481 806647328_2.3 233711812 806647328_2.8 806647328_6.8"
SEARCH, NEW = "#4d4d4d", style.BLUE
plt.rcParams["axes.grid"] = False


def folded(tic, P=None):
    """hours from mid-transit, brightness and error (%) of both sets of data, and the fitted transit"""
    x = timing.s[(timing.s.tic == tic) & (timing.s.kind == paths.NEW if P is None else timing.s.P == P)].iloc[
        0
    ]
    r = pd.read_parquet(paths.WORK + "out/refit.parquet").query("tic == @tic and P0 == @x.P").iloc[0]
    D = fold.DUR[x.d] * fold.DT
    F, _, t0, _ = search_star.download(tic, x.P)
    T, Y, W, _ = sheet.folded(F, t0, r.P, r.T0, D, search_star.CLOCK[tic])
    edges = np.linspace(-2.75 * D, 2.75 * D, 12)
    out = {}
    h, y, e = sheet.binned(T, Y, W, edges)
    out["search"] = pd.DataFrame(dict(h=24 * h, y=100 * y, e=100 * e))
    t, y, w = [], [], []
    for q in unseen.load(x, True):
        s = 1.4826 * np.median(np.abs(q["flux"]))
        n = np.round((q["time"] - r.T0) / r.P)
        p = q["time"] - r.T0 - n * r.P
        for one in np.unique(n):
            k = (n == one) & (np.abs(p) < 2.75 * D)
            off = k & (np.abs(p) > 0.75 * D)
            if off.sum() > 4 and np.std(q["flux"][off]) > 3 * s:
                continue  # a glitch of the instrument
            t.append(p[k])
            y.append(q["flux"][k])
            w.append(np.full(k.sum(), s**-2))
    if t:
        t, y, w = map(np.concatenate, (t, y, w))
        i = np.digitize(t, edges) - 1
        q = [
            ((edges[j] + edges[j + 1]) / 2, np.average(y[i == j], weights=w[i == j]), w[i == j].sum() ** -0.5)
            for j in range(len(edges) - 1)
            if (i == j).any()
        ]
        out["new"] = pd.DataFrame(q, columns=["h", "y", "e"]) * [24, 100, 100]
        n = out["new"]
        off = n[abs(n.h) > 18 * D]
        n.y -= np.average(off.y, weights=off.e**-2)
        n.e *= max(1, np.sqrt((((off.y - off.y.mean()) / off.e) ** 2).sum() / (len(off) - 1)))  # real scatter
    s = pd.read_parquet(stars.TARGETS).set_index("tic").loc[tic]
    g = np.linspace(-2.75 * D, 2.75 * D, 400)
    m = fit.model(g, r.P, r.rprs, r.b, stars.mass(s), float(s.RADIUS))
    return out, (24 * g, 100 * m), r


def panel(ax, tic, P=None, title=True):
    d, (g, m), r = folded(tic, P)
    ax.axhline(0, color="#bfbfbf", lw=1, zorder=0)
    ax.plot(g, m, color="#bfbfbf", lw=2, zorder=1)
    w = d["search"].h.diff().median()
    for k, c, o in (("search", SEARCH, -0.12), ("new", NEW, 0.12)):
        if k in d:
            q = d[k]
            ax.errorbar(q.h + (o * w if "new" in d else 0), q.y, q.e, fmt="o", ms=4.5, lw=1.2, color=c)
    if title:
        ax.set_title(f"TIC {tic}, {r.P:.3f} d", fontsize=10)


def legend(fig, **kw):
    k = [plt.Line2D([], [], marker="o", ls="", color=a) for a in (SEARCH, NEW)]
    k += [plt.Line2D([], [], color="#bfbfbf", lw=2)]
    names = ["data the search read", "data it never read", "fitted planet"]
    fig.legend(k, names, loc="upper left", ncols=3, frameon=False, **kw)


def upload(tic, period):
    """the light curve with the fitted transit that ExoFOP asks for with a new candidate"""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    s = timing.s[timing.s.tic == tic]
    panel(ax, tic, min(s.P, key=lambda p: abs(p - period)), title=False)
    x = (
        pd.read_csv(paths.RESULTS + "parameters.csv")
        .query("tic == @tic and abs(period_d - @period) < 0.01")
        .iloc[0]
    )
    ax.set_title(
        f"TIC {tic}.01: period {x.period_d:.6f} d, transit at BJD {x.transit_BJD:.4f}, "
        f"depth {x.depth_ppm:.0f} ppm",
        fontsize=8.5,
        fontweight="normal",
    )
    ax.set_xlabel("hours from mid-transit")
    ax.set_ylabel("brightness (%)")
    legend(fig, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"paper/exofop/TIC{tic}.01_transit.png", dpi=200)
    plt.close(fig)


def figure(names, path, cols=3):
    s = timing.s[timing.s.kind.isin(paths.CHECKED)]
    known = {paths.name(x.tic, x.P): (x.tic, x.P) for x in s.itertuples()}
    each = [next(x for k, x in known.items() if k.startswith(n)) for n in names]
    rows = int(np.ceil(len(each) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 2.7 * rows + 0.5), squeeze=False)
    for ax, signal in zip(axes.flat, each):
        panel(ax, *signal)
    for ax in axes[-1]:
        ax.set_xlabel("hours from mid-transit")
    for ax in axes[:, 0]:
        ax.set_ylabel("brightness (%)")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (2.7 * rows + 0.5)))
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    import exofop

    figure(ORDER.split(), paths.RESULTS + "transits.png")
    for r in exofop.rows(*exofop.SEARCHES[int(stars.LARGE)]):
        upload(int(r["target"][3:-3]), float(r["period"]))
