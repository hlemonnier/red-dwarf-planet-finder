"""Control experiment for false alarms: every light curve is cut in half-day blocks that are put back in a random order inside
their sector. Each dip, flare and glitch of the star is kept, but nothing can repeat at a fixed period any more except by chance."""

import numpy as np

L = 72


def order(tic, nsec, n):
    """order[s,i] = bin of the original light curve that is moved to bin i"""
    g = np.random.default_rng([int(tic), 71])
    k = int(np.ceil(n / L))
    o = []
    for _ in range(nsec):
        b = [np.arange(j * L, min((j + 1) * L, n)) for j in range(k)]
        o.append(np.concatenate([b[j] for j in g.permutation(k)]))
    return np.stack(o)


def apply(A, o):
    return np.stack([A[s][..., o[s]] for s in range(len(o))])


def times(t0, o, dt):
    """new time of every original bin"""
    t = np.empty(o.shape)
    i = np.arange(o.shape[1])
    for s in range(len(o)):
        t[s, o[s]] = t0[s] + i * dt
    return t
