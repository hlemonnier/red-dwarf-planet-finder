"""How active each star is: scatter of the flux averaged over 3 hours, against what pure white noise would give; and flares per day."""

import numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
import concurrent.futures as cf


def part(a):
    fd, i, j = a
    F = np.load(f"data/pack/F{fd}.npy", mmap_mode="r")[i:j, 0].astype(np.float32)
    s = 1.4826 * np.nanmedian(np.abs(F[:, 2:] - 2 * F[:, 1:-1] + F[:, :-2]), 1) / 6**0.5
    g = F[:, :4194].reshape(len(F), -1, 18)
    n = np.isfinite(g).sum(2)
    m = np.where(n >= 9, np.nanmean(g, 2), np.nan)
    q = np.nanpercentile(m, [5, 95], axis=1)
    amp = (q[1] - q[0]) / 2
    d = (
        F - np.repeat(np.nanmedian(g, 2), 18, 1)[:, : F.shape[1]]
        if False
        else F[:, :4194] - np.repeat(np.nanmedian(g, 2), 18, 1)
    )
    fl = np.nansum((d[:, 1:] > 5 * s[:, None]) & (d[:, :-1] > 5 * s[:, None]), 1) / (
        np.isfinite(F).sum(1) / 144
    )
    return pd.DataFrame(dict(noise=s, amp=amp, act=amp / (1.645 * s / 18**0.5), flare=fl))


if __name__ == "__main__":
    for fd in (0, 1):
        M = pd.read_parquet(f"data/pack/M{fd}.parquet")
        J = [(fd, i, min(i + 2000, len(M))) for i in range(0, len(M), 2000)]
        with cf.ProcessPoolExecutor(4) as ex:
            r = pd.concat(list(ex.map(part, J)), ignore_index=True)
        r["tic"] = M.tic
        r["sector"] = M.sector
        r.to_parquet(f"data/act{fd}.parquet")
    r = pd.concat([pd.read_parquet(f"data/act{f}.parquet") for f in (0, 1)])
    print(r.describe(percentiles=[0.1, 0.33, 0.5, 0.67, 0.9]).round(4).to_string())
