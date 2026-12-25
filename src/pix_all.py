"""Pixel test of a list of signals: which star makes the dip? usage: pix_all.py signals.parquet out.parquet [sectors per star]"""

import sys, warnings, traceback, numpy as np, pandas as pd, concurrent.futures as cf

warnings.filterwarnings("ignore")
import fold, pixels, tic as ticmod


def one(a):
    tic, P, ep, d, ra, de, Tm, K = a
    o = dict(tic=tic, P=P)
    try:
        R = []
        st = None
        for sec, key in K:
            try:
                r = pixels.difference(key, P, ep, fold.DUR[d] * fold.DT)
            except Exception:
                continue
            if r is None:
                continue
            if st is None:
                st = ticmod.around(
                    ra, de, tic, Tm, 2000 + (int(sec) * 27 + 1325 - 27 + 2457000 - 2451545) / 365.25
                )
            z = pixels.locate(r, st.ra[0], st.dec[0], st[["ra", "dec", "Tmag"]].values.astype(float))
            R.append((sec, z))
        if not R:
            return dict(o, pix_n=0)
        w = np.array([z["snr"] for _, z in R]) ** 2
        chi = np.sum([z["chi"] for _, z in R], 0)
        j = int(chi.argmin())
        amp = np.array([z["amp"][0] for _, z in R])
        T = st.Tmag.values.astype(float)
        dep = np.array([z["depth"] for _, z in R])
        D = (dep * w[:, None]).sum(0) / w.sum()
        return dict(
            o,
            pix_n=len(R),
            pix_snr=np.sqrt(w.sum()),
            pix_dx=float(sum(q * z["dx"] for q, (_, z) in zip(w, R)) / w.sum()),
            pix_dy=float(sum(q * z["dy"] for q, (_, z) in zip(w, R)) / w.sum()),
            pix_dchi=chi[0] - chi.min(),
            pix_best=int(st.ID[j]),
            pix_best_sep=float(st.sep[j]),
            pix_best_T=T[j],
            pix_best_depth=D[j],
            pix_depth=D[0],
            pix_free=chi[0] - sum(z["chi_free"] for _, z in R),
            contam=float((10 ** (-0.4 * (T[1:] - T[0])))[st.sep.values[1:] < 42].sum()),
            nstar=len(st),
        )
    except Exception:
        return dict(o, err=traceback.format_exc()[-300:])


if __name__ == "__main__":
    v = pd.read_parquet(sys.argv[1])
    m = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    k = pd.read_parquet("data/todo.parquet")
    k = k[k.tic.isin(v.tic)].groupby("tic")
    S = pd.read_parquet("data/targets.parquet").set_index("tic")
    J = []
    for x in v.itertuples():
        g = k.get_group(x.tic).sort_values("sector")
        dep = dict(
            (int(q.split(":")[0]), float(q.split(":")[1].split("+-")[1])) for q in x.sectors.split(",")
        )  # the sectors with the most information on this signal
        g = g[g.sector.isin(dep)]
        g = g.assign(e=g.sector.map(dep)).sort_values("e").head(m)
        s = S.loc[x.tic]
        J.append(
            (
                int(x.tic),
                float(x.P),
                float(x.ep),
                int(x.d),
                float(s.RA_OBJ),
                float(s.DEC_OBJ),
                float(s.TESSMAG),
                list(zip(g.sector, g.key)),
            )
        )
    with cf.ProcessPoolExecutor(8) as ex:
        r = list(ex.map(one, J))
    o = pd.DataFrame(r)
    o.to_parquet(sys.argv[2])
    print(
        len(o),
        "errors",
        o.err.notna().sum() if "err" in o else 0,
        o.err.dropna().head(2).tolist() if "err" in o else "",
    )
