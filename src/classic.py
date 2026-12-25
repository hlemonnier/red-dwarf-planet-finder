"""Classical yardstick 1: running median detrending + matched box filter with the noise measured on the star itself."""

import torch, torch.nn.functional as F, net


def matched(f3, win=145, clip=4.0):
    f = f3[:, 0]
    s = net.noise(f)[:, None]
    z = f / s
    r = z - net.runmed(z, win)
    ok = torch.isfinite(r)
    r = torch.where(ok, r, torch.zeros_like(r))
    sd = 1.4826 * torch.where(ok, r, torch.full_like(r, float("nan"))).abs().nanmedian(1).values[:, None]
    up = r > clip * sd
    ok = ok & ~up
    r = r * ok  # flares removed
    A = []
    B = []
    c = F.pad(r.cumsum(1), (1, 0))
    k = F.pad(ok.float().cumsum(1), (1, 0))
    n = f.shape[1]
    i = torch.arange(n, device=f.device)
    for w in net.DUR:
        l = w // 2
        hi = (i + w - l).clamp(max=n)
        lo = (i - l).clamp(min=0)
        a = -(c[:, hi] - c[:, lo])
        m = k[:, hi] - k[:, lo]
        q = torch.where(m >= 0.5 * w, a / m.clamp(min=1).sqrt(), torch.full_like(a, float("nan")))
        v = (
            1.4826 * (q - q.nanmedian(1, keepdim=True).values).abs().nanmedian(1).values[:, None]
        ) ** 2  # variance per bin at this duration
        v = v.clamp(min=0.5)
        A.append(a / v)
        B.append(m / v)
    return torch.stack(A, 1), torch.stack(B, 1), s
