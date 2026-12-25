"""Size and orbit of each finalist: period and date from all the data (ephemeris.py: 2-minute, plus the unseen sectors when they exist),
then planet radius and impact parameter on the folded transit, with the density of the star known to 15%.
usage: fit.py signals.parquet out.parquet"""

import sys, warnings, traceback, numpy as np, pandas as pd, concurrent.futures as cf, batman

warnings.filterwarnings("ignore")
import confirm, ephemeris, fold, search_star, sheet, vet_all

DT = fold.DT


def model(t, P, rp, b, M, R, rho=1.0, exp=DT):
    p = batman.TransitParams()
    p.t0 = 0.0
    p.per = P
    p.rp = rp
    p.a = ((M * (P / 365.25) ** 2) ** (1 / 3) / (0.00465047 * R)) * rho ** (1 / 3)
    p.inc = np.degrees(np.arccos(min(b / p.a, 1)))
    p.ecc = 0.0
    p.w = 90.0
    p.u = [0.25, 0.28]
    p.limb_dark = "quadratic"
    return batman.TransitModel(p, t, supersample_factor=5 if exp else 1, exp_time=exp).light_curve(p) - 1


def quick_look(tic, seen):
    """full-frame light curves of the sectors that the search did not read, from the Quick Look Pipeline"""
    q = (confirm.get(tic, k) for k in range(1, 99) if k not in seen)
    return [(t, f, np.median(np.diff(t))) for _, t, f in (x for x in q if x is not None)]


def one(a):
    """a: star, period, date, index of the duration, and light curves (time, brightness, exposure) that the search did not read"""
    tic, P, ep, d, new = a
    o = dict(tic=tic, P0=P)
    try:
        S, _ = vet_all.star()
        s = S.loc[tic]
        R = float(s.RADIUS)
        M = float(np.clip(R, 0.09, 0.65))
        D = fold.DUR[d] * DT
        F, _, t0, _ = search_star.download(tic)
        C = search_star.CLOCK[tic]
        read = ephemeris.two_minute(tic)
        when = ephemeris.measure(read + new, P, ep, D, M, R, len(read))
        P1, E1 = when["P"], when["T0"]
        t, y, w, k = sheet.folded(F, t0, P1, E1, D, C)
        g = np.abs(t) < 3 * D
        t, y, w = t[g], y[g], w[g]
        e = np.arange(-3 * D, 3 * D + 1e-9, DT if len(F) < 8 and P1 > 8 else DT / 2)
        b = sheet.binned(t, y, w, e)
        tb, yb, wb = b[0], b[1], 1 / b[2] ** 2
        rng = np.random.default_rng(1)
        best = []
        rs = np.sqrt(
            max(-np.average(yb[np.abs(tb) < 0.3 * D], weights=wb[np.abs(tb) < 0.3 * D]), 1e-5)
        ) * np.linspace(0.6, 2.2, 33)
        bs = np.linspace(0, 1, 21)
        sh = np.arange(-3, 4) * DT / 2
        H = []
        for rh in (0.72, 0.85, 1.0, 1.18, 1.38):
            for b0 in bs:
                for r in rs:
                    m = model(tb, P1, r, b0, M, R, rh)
                    for q in sh:
                        mm = np.interp(tb, tb + q, m)
                        c = (wb * (yb - mm)).sum() / wb.sum()
                        H.append((r, b0, rh, ((yb - mm - c) ** 2 * wb).sum() + (np.log(rh) / 0.15) ** 2))
        H = np.array(H)
        ww = np.exp(-(H[:, 3] - H[:, 3].min()) / 2)
        ww /= ww.sum()
        q = lambda x, f: (lambda i: x[i][np.searchsorted(ww[i].cumsum(), f)])(np.argsort(x))
        r50, r16, r84 = [q(H[:, 0], f) for f in (0.5, 0.16, 0.84)]
        aR = (M * (P1 / 365.25) ** 2) ** (1 / 3) / (0.00465047 * R)
        flatchi = (((yb - np.average(yb, weights=wb)) ** 2) * wb).sum() - H[:, 3].min()
        err = lambda x: R / 0.0091577 * x
        return dict(
            o,
            P=P1,
            P_err=when["P_err"],
            T0=E1,
            T0_err=when["T0_err"],
            rprs=r50,
            Rp=err(r50),
            Rp_lo=err(np.hypot(r50 - r16, 0.05 * r50)),
            Rp_hi=err(np.hypot(r84 - r50, 0.05 * r50)),
            b=q(H[:, 1], 0.5),
            b_lo=q(H[:, 1], 0.16),
            b_hi=q(H[:, 1], 0.84),
            chi=H[:, 3].min(),
            nbin=len(tb),
            dchi=flatchi,
            Teq=float(s.TEFF) * np.sqrt(1 / (2 * aR)),
            insol=(float(s.TEFF) / 5772) ** 4 / (aR / 215.03 * 1) ** 2 / 1.0
            if False
            else (R**2 * (float(s.TEFF) / 5772) ** 4) / ((aR * R * 0.00465047) ** 2),
            a_au=aR * R * 0.00465047,
            used_new=len(new),
            other_period=when["other"],
        )
    except Exception:
        return dict(o, err=traceback.format_exc()[-500:])


def main(x):
    seen = set(pd.read_parquet("data/todo.parquet").query("tic == @x.tic").sector)
    new = quick_look(int(x.tic), seen) if getattr(x, "use", False) else []
    return one((int(x.tic), float(x.P), float(x.ep), int(x.d), new))


if __name__ == "__main__":
    v = pd.read_parquet(sys.argv[1])
    with cf.ProcessPoolExecutor(4) as ex:
        r = list(ex.map(main, [x for _, x in v.iterrows()]))
    o = pd.DataFrame(r)
    o.to_parquet(sys.argv[2])
    print(len(o), "errors", o.err.dropna().head(2).tolist() if "err" in o else 0)
