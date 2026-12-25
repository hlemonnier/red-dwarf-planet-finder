"""One page per signal: raw light curve, folded data, depth by sector, odd and even transits, pixels."""

import sys, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fold, vet, gp, pixels, tic as ticmod, vet_all

BL, OR, AQ, TX, T2, GR = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": "#cfcfcf",
        "axes.labelcolor": T2,
        "xtick.color": T2,
        "ytick.color": T2,
        "text.color": TX,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GR,
        "grid.linewidth": 0.6,
    }
)


def folded(F, t0, P, ep, D, clock=None):
    """clock: true time of every bin (vet_all.clock), otherwise an even grid from the start of each sector"""
    T, Y, W, K = [], [], [], []
    for i in range(len(F)):
        t = t0[i] + np.arange(F.shape[2]) * fold.DT if clock is None else clock[i]
        ph = vet.phase(t, P, ep)
        f = F[i, 0].astype(float)
        y = vet.flat(f, mask=np.abs(ph) < 0.75 * D)
        s = gp.noise(f)
        g = np.isfinite(y) & (y < 5 * s)
        T.append(ph[g])
        Y.append(y[g])
        W.append(np.full(g.sum(), 1 / s**2))
        K.append(np.round((t[g] - ep) / P).astype(int))
    return map(np.concatenate, (T, Y, W, K))


def binned(T, Y, W, e):
    i = np.digitize(T, e) - 1
    o = []
    for k in range(len(e) - 1):
        m = i == k
        if m.sum() > 2:
            w = W[m]
            o.append(
                (
                    e[k : k + 2].mean(),
                    (w * Y[m]).sum() / w.sum(),
                    max(1 / np.sqrt(w.sum()), 1.25 * np.std(Y[m]) / np.sqrt(m.sum())),
                )
            )
    return np.array(o).reshape(-1, 3).T


def page(tic, P, ep, d, out, title="", keys=None, maxsec=6):
    S, _ = vet_all.star()
    s = S.loc[tic]
    F, X, t0, sec = vet_all.data(tic)
    D = fold.DUR[d] * fold.DT
    T, Y, W, K = folded(F, t0, P, ep, D)
    fig = plt.figure(figsize=(12, 8.2), dpi=130)
    g = fig.add_gridspec(3, 4, hspace=0.55, wspace=0.34)
    j = int(np.argmin([gp.noise(f[0].astype(float)) for f in F]))
    ax = fig.add_subplot(g[0, :])
    t = t0[j] + np.arange(F.shape[2]) * fold.DT
    ax.plot(t, F[j, 0] * 100, ".", ms=1.6, color=T2)
    [
        ax.axvline(x, color=OR, lw=1, alpha=0.8, ymax=0.07)
        for x in np.arange(ep + np.ceil((t[0] - ep) / P) * P, t[-1], P)
    ]
    q = np.nanpercentile(F[j, 0] * 100, [0.2, 99.6])
    ax.set_ylim(q[0] - 0.3 * (q[1] - q[0]), q[1] + 0.25 * (q[1] - q[0]))
    ax.set_title(f"Brightness as recorded, sector {sec[j]} (orange ticks: predicted transits)")
    ax.set_ylabel("change (%)")
    ax.set_xlabel("time (BJD - 2457000)")
    ax = fig.add_subplot(g[1, :2])
    m = np.abs(T) < 5 * D
    ax.plot(T[m] * 24, Y[m] * 1e6, ".", ms=1.5, color="#c9c9c9")
    b = binned(T[m], Y[m], W[m], np.arange(-5 * D, 5 * D + 1e-9, D / 4))
    ax.errorbar(b[0] * 24, b[1] * 1e6, b[2] * 1e6, fmt="o", ms=4.5, color=BL, lw=1.2)
    lim = max(np.abs(b[1]).max() * 1e6 * 2.2, 6 * b[2].max() * 1e6)
    ax.set_ylim(-lim, lim * 0.7)
    ax.set_title(f"All transits together, P = {P:.5f} d")
    ax.set_xlabel("hours from mid-transit")
    ax.set_ylabel("ppm")
    ax = fig.add_subplot(g[1, 2:])
    e = np.arange(-P / 2, P / 2 + 1e-9, max(D / 2, P / 120))
    b = binned(T, Y, W, e)
    ax.errorbar(b[0] / P, b[1] * 1e6, b[2] * 1e6, fmt="o", ms=3, color=BL, lw=0.9)
    ax.set_title("Whole orbit (a second dip would mean two stars)")
    ax.set_xlabel("phase")
    ax.set_ylabel("ppm")
    for c, (z, n) in enumerate(((1, "Odd"), (0, "Even"))):
        ax = fig.add_subplot(g[2, c])
        m = (np.abs(T) < 3 * D) & (K % 2 == z)
        ax.set_title(f"{n} transits")
        ax.set_xlabel("hours")
        ax.set_ylim(-lim, lim * 0.7)
        if m.sum() > 20:
            b = binned(T[m], Y[m], W[m], np.arange(-3 * D, 3 * D + 1e-9, D / 3))
            ax.errorbar(b[0] * 24, b[1] * 1e6, b[2] * 1e6, fmt="o", ms=4, color=BL, lw=1.1)
        if c == 0:
            ax.set_ylabel("ppm")
    info = {}
    L = keys[keys.tic == tic] if keys is not None else None
    a = fig.add_subplot(g[2, 2])
    a2 = fig.add_subplot(g[2, 3])
    if L is not None:
        st = ticmod.around(
            s.RA_OBJ, s.DEC_OBJ, tic, s.TESSMAG, 2000 + (np.median(t0) + 2457000 - 2451545) / 365.25
        )
        R = []
        for k in L.sort_values("sector").itertuples():
            if len(R) >= maxsec:
                break
            try:
                r = pixels.difference(k.key, P, ep, D)
            except Exception as x:
                continue
            if r is None:
                continue
            z = pixels.locate(r, st.ra[0], st.dec[0], st[["ra", "dec", "Tmag"]].values.astype(float))
            z["sector"] = k.sector
            z["r"] = r
            R.append(z)
        if R:
            w = np.array([z["snr"] for z in R])
            b = R[int(w.argmax())]
            r = b["r"]
            v = np.nanmax(np.abs(r["diff"]))
            im = a.imshow(
                r["diff"],
                origin="lower",
                cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", [OR, "#f1f1f1", BL]),
                vmin=-v,
                vmax=v,
            )
            a.plot(b["sx"][0], b["sy"][0], "*", ms=11, color=TX, mec="w")
            n = st.Tmag.values.astype(float)
            [
                a.plot(x, y, "o", ms=max(2, 7 - (q - n[0])), mfc="none", mec=TX, lw=0.8)
                for x, y, q in zip(b["sx"][1:], b["sy"][1:], n[1:])
            ]
            a.set_xlim(-0.5, r["diff"].shape[1] - 0.5)
            a.set_ylim(-0.5, r["diff"].shape[0] - 0.5)
            a.grid(False)
            a.set_title(f"Pixels that dim, sector {b['sector']}")
            chi = np.sum([z["chi"] for z in R], 0)
            amp = np.array([z["dx"] for z in R]), np.array([z["dy"] for z in R])
            ww = w**2
            info = dict(
                pix_dx=(amp[0] * ww).sum() / ww.sum(),
                pix_dy=(amp[1] * ww).sum() / ww.sum(),
                pix_snr=np.sqrt(ww.sum()),
                pix_dchi=chi[0] - chi.min(),
                pix_best=int(st.ID[int(chi.argmin())]),
                pix_best_sep=float(st.sep[int(chi.argmin())]),
                pix_free=chi[0] - sum(z["chi_free"] for z in R),
                pix_n=len(R),
                contam=float((10 ** (-0.4 * (st.Tmag.astype(float) - s.TESSMAG)))[1:][st.sep[1:] < 42].sum()),
            )
            a2.plot(*amp, "o", ms=5, color=BL)
            a2.plot(0, 0, "*", ms=12, color=TX)
            a2.plot(info["pix_dx"], info["pix_dy"], "D", ms=6, color=OR)
            a2.set_xlim(45, -45)
            a2.set_ylim(-45, 45)
            a2.set_title("Dip position by sector (arcsec)")
            [
                a2.plot(
                    (x - st.ra[0]) * 3600 * np.cos(np.radians(s.DEC_OBJ)),
                    (y - st.dec[0]) * 3600,
                    "o",
                    mfc="none",
                    mec=T2,
                    ms=max(2, 7 - (q - n[0])),
                )
                for x, y, q in zip(st.ra[1:], st.dec[1:], n[1:])
            ]
    fig.suptitle(title or f"TIC {tic}", x=0.125, ha="left", fontsize=12, fontweight="bold", y=0.955)
    fig.savefig(out, bbox_inches="tight", facecolor="w")
    plt.close(fig)
    return info
