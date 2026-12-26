"""The learned transit likelihood. Input: the light curve as it is (no detrending), sky background, star position, pointing.
Output: for every time and nine durations, the coefficients (a,b) of the log-likelihood of a transit depth, a*x - b*x^2/2."""

import math, torch, torch.nn as nn, torch.nn.functional as F

DUR = [4, 6, 9, 12, 18, 27, 40, 58, 84]
DT = 10 / 1440.0


def shape(t, D, b, k, u1, u2):
    """limb-darkened transit profile of a small planet, 1 at mid-transit. t, D in the same unit"""
    z = torch.sqrt(b**2 + ((1 + k) ** 2 - b**2) * (2 * t / D) ** 2)
    g = ((1 + k - z) / (2 * k)).clamp(0, 1)
    g = g * g * (3 - 2 * g)
    I = lambda r: 1 - u1 * (1 - r) - u2 * (1 - r) ** 2
    mu = torch.sqrt((1 - z.clamp(max=0.995) ** 2))
    mu0 = torch.sqrt(1 - b.clamp(max=0.995) ** 2)
    g0 = ((1 + k - b) / (2 * k)).clamp(1e-3, 1)
    g0 = g0 * g0 * (3 - 2 * g0)
    return g * I(mu) / (I(mu0) * g0)


def noise(f):
    """white noise of the 10-minute flux from second differences, robust to spots and flares"""
    d = f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]
    return (1.4826 * torch.nanmedian(d.abs(), 1).values / math.sqrt(6)).clamp(min=1e-6)


def runmed(f, w, s=6):
    """running median over w bins, evaluated every s bins and interpolated. NaN-aware"""
    n = f.shape[1]
    h = w // 2
    x = F.pad(f[:, None], (h, h), value=float("nan"))[:, 0].unfold(1, w, s)[:, :, ::3]
    m = torch.nanmedian(x, 2).values
    ok = torch.isfinite(m)
    m = torch.where(ok, m, torch.zeros_like(m))
    p = (torch.arange(n, device=f.device) / s).clamp(max=m.shape[1] - 1)
    i = p.long()
    j = (i + 1).clamp(max=m.shape[1] - 1)
    w_ = (p - i).to(f.dtype)
    return m[:, i] * (1 - w_) + m[:, j] * w_


def inputs(f3, x5):
    """f3: (B,3,n) flux mean, min, max relative to the median. x5: background, two centroids, pointing, fraction of good data"""
    f = f3[:, 0]
    s = noise(f)[:, None]
    ok = torch.isfinite(f)
    z = f / s
    sq = lambda v: 10 * torch.asinh(v / 10)
    n0 = lambda v: torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    c = [sq(z - runmed(z, w)) for w in (73, 145, 433)] + [torch.asinh(z / 5)]
    d = torch.zeros_like(z) * float("nan")
    d[:, 1:] = z[:, 1:] - z[:, :-1]
    c.append(sq(d))
    c += [sq((f3[:, 1] - f) / s), sq((f3[:, 2] - f) / s)]
    c += [x5[:, i].float() for i in range(4)] + [
        n0(x5[:, 4].float()),
        ok.float(),
        torch.log(s).expand_as(z) / 3 + 2,
    ]
    return torch.stack([n0(v) for v in c], 1), s


class Res(nn.Module):
    def __init__(s, c, d=1, k=5):
        super().__init__()
        s.a = nn.Conv1d(c, 2 * c, k, padding=d * (k // 2), dilation=d)
        s.b = nn.Conv1d(c, c, 1)
        s.g = nn.GroupNorm(1, c)
        s.w = nn.Parameter(torch.full((1, c, 1), 0.2))

    def forward(s, x):
        u, v = s.a(s.g(x)).chunk(2, 1)
        return x + s.w * s.b(u * torch.sigmoid(v))


class Net(nn.Module):
    def __init__(s, ci=14, ch=(48, 64, 96, 128, 192), tl=4, H=24):
        super().__init__()
        s.stem = nn.Conv1d(ci, ch[0], 7, padding=3)
        s.e = nn.ModuleList()
        s.dn = nn.ModuleList()
        s.up = nn.ModuleList()
        s.d = nn.ModuleList()
        for i, c in enumerate(ch):
            s.e.append(nn.Sequential(Res(c), Res(c, 2)))
            if i < len(ch) - 1:
                s.dn.append(nn.Conv1d(c, ch[i + 1], 4, 2, 1))
                s.up.append(nn.ConvTranspose1d(ch[i + 1], c, 4, 2, 1))
                s.d.append(nn.Sequential(Res(c), Res(c, 2)))
        c = ch[-1]
        s.tr = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(c, 6, 2 * c, 0.0, "gelu", batch_first=True, norm_first=True),
            tl,
            enable_nested_tensor=False,
        )
        s.register_buffer("fr", torch.exp(torch.linspace(0, -6, c // 2)))
        s.h = nn.Conv1d(ch[0], H, 1)
        s.oa = nn.ModuleList([nn.Conv1d(ch[0] + H, 2, 1) for _ in DUR])
        for o in s.oa:
            nn.init.zeros_(o.weight)
            o.bias.data = torch.tensor([0.0, -1.0])

    def forward(s, x):
        n = x.shape[2]
        x = F.pad(x, (0, (-n) % 16))
        x = s.stem(x)
        sk = []
        for i, e in enumerate(s.e):
            x = e(x)
            if i < len(s.dn):
                sk.append(x)
                x = s.dn[i](x)
        p = torch.arange(x.shape[2], device=x.device)[:, None] * s.fr * 0.5
        x = s.tr(x.transpose(1, 2) + torch.cat([p.sin(), p.cos()], 1)[None]).transpose(1, 2)
        for i in reversed(range(len(s.dn))):
            x = s.d[i](s.up[i](x) + sk[i])
        h = s.h(x)
        c = F.pad(torch.cumsum(h.float(), 2), (1, 0))
        o = []
        for w, m in zip(DUR, s.oa):
            l = w // 2
            r = w - l
            N = h.shape[2]
            i = torch.arange(N, device=x.device)
            q = (c[:, :, (i + r).clamp(max=N)] - c[:, :, (i - l).clamp(min=0)]) / w**0.5
            o.append(m(torch.cat([x, q.to(x.dtype)], 1)))
        o = torch.stack(o, 2)[..., :n].float()  # (B,2,dur,n)
        w = torch.tensor(DUR, device=x.device).float()[None, :, None]
        return o[:, 0] * w.sqrt(), F.softplus(o[:, 1]) * w  # a, b in units of the white noise


def nll(a, b, x, lam):
    """minus log posterior of the depth x>0 under a half-normal prior of precision lam"""
    B = b + lam
    m = a / B.sqrt()
    return -(a * x - B * x * x / 2) + m * m / 2 + torch.special.log_ndtr(m) + 0.5 * torch.log(2 * math.pi / B)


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


def pick(a, q):
    return torch.gather(a.flatten(1), 1, q["d"] * a.shape[2] + q["i"])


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
