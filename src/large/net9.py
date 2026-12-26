"""The network of src/net.py with nine durations instead of six, up to 14 hours: planets take longer to cross a larger star.

inject and loss are those of src/net.py, with much deeper transits added: giant planets on bright stars."""

import math, torch, torch.nn.functional as F
import net

net.DUR = DUR = [4, 6, 9, 12, 18, 27, 40, 58, 84]
from net import Net, inputs, nll, noise, pick, shape  # noqa: E402, F401


def inject(f3, K, g=None, cmax=12.0, big=0.0):
    """add K transits per light curve; returns the new flux and (bin, duration index, depth, prior precision, valid)"""
    B, _, n = f3.shape
    dv = f3.device
    R = lambda *s: torch.rand(*s, device=dv, generator=g)
    sg = noise(f3[:, 0])[:, None]
    di = torch.randint(0, len(DUR), (B, K), device=dv, generator=g)
    Dg = torch.tensor(DUR, device=dv).float()[di]
    D = Dg * torch.exp((R(B, K) - 0.5) * 0.4)
    slot = n / K
    tc = (torch.arange(K, device=dv) + 0.12 + 0.76 * R(B, K)) * slot
    b = R(B, K) * 0.9
    k = 0.02 + 0.13 * R(B, K)
    u1 = 0.1 + 0.35 * R(B, K)
    u2 = 0.1 + 0.35 * R(B, K)
    c = torch.exp(R(B, K) * math.log(cmax))
    if big:  # one transit in five is much deeper, up to ten times cmax: giant planets on bright stars
        c = torch.where(R(B, K) < big, cmax * torch.exp(R(B, K) * math.log(10.0)), c)
    s = c * sg / Dg.sqrt()
    x = torch.randn(B, K, device=dv, generator=g).abs() * s
    x = x.clamp(max=0.6)
    t = (
        torch.arange(n, device=dv).float()[None, None]
        + ((torch.arange(5, device=dv).float() - 2) / 5)[:, None, None, None]
    )  # five 2-minute cadences per bin
    q = lambda v: v[None, :, :, None]
    h = shape(t - q(tc), q(D), q(b), q(k), q(u1), q(u2)).mean(0)
    m = 1 - (x[:, :, None] * h).sum(1)
    y = (1 + f3) * m[:, None] - 1
    i = tc.round().long().clamp(0, n - 1)
    ok = torch.isfinite(f3[:, 0]).float()
    cs = F.pad(ok.cumsum(1), (1, 0))
    w = Dg.long()
    cov = (
        torch.gather(cs, 1, (i + (w - w // 2)).clamp(max=n)) - torch.gather(cs, 1, (i - w // 2).clamp(min=0))
    ) / w
    return y, dict(i=i, d=di, x=x, lam=1 / s**2, ok=cov > 0.4)


def loss(net, f3, x5, K=6, g=None, amp=False, cmax=12.0, big=0.0):
    y, q = inject(f3, K, g, cmax, big)
    with torch.no_grad():
        u, s = inputs(y, x5)
    with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=amp):
        a, b = net(u)
    a, b = pick(a, q), pick(b, q)
    X = q["x"] / s
    L = q["lam"] * s**2
    return nll(a, b, X, L) - nll(torch.zeros_like(a), torch.zeros_like(a), X, L), a, b, X, q
