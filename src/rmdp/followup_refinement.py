"""Numerically stable entropy terms for constrained mirror projections."""
import numpy as np


def _entropy_logs(x, y):
    """Log of coordinate KL(x||y), including accurate nearly equal arguments."""
    x, y = np.asarray(x), np.asarray(y)
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError('Entropy divergence requires positive coordinates')
    t = np.log(x)-np.log(y)
    near = np.abs(x-y) <= .5*y
    t[near] = np.log1p((x[near]-y[near])/y[near])
    logs = np.full_like(t, -np.inf)
    large = t > .5
    logs[large] = np.log(x[large])+np.log(t[large]-1+np.exp(-t[large]))
    small = t < -.5
    logs[small] = np.log(y[small])+np.log1p(np.exp(t[small])*(t[small]-1))
    middle = ~(large | small)
    tm = t[middle]
    h = (tm-1)*np.expm1(tm)+tm
    close = np.abs(tm) < 1e-3
    tc = tm[close]
    h[close] = tc*tc*(.5+tc*(1/3+tc*(1/8+tc*(1/30+tc/144))))
    positive = h > 0
    part = np.full_like(tm, -np.inf)
    part[positive] = np.log(y[middle][positive])+np.log(h[positive])
    logs[middle] = part
    return logs.ravel()
