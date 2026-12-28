"""实驻波接触的基波力 / First harmonic of a collinear periodic Jenkins contact.

N = max(p + b cos θ, 0), E = e cos θ. The two tangents have one fixed
direction, chosen so e >= 0. Forces only, no DC, Jacobian or trajectory.
"""

from functools import lru_cache

import numpy as np


def _arc(x):
    """∫_x^1 √(1-s²) ds. Series near x = 1 prevents cancellation."""
    a = np.arccos(np.clip(x, -1, 1))
    return np.where(a < 1e-3, a**3 * (1 / 3 - a * a / 15), (a - np.sin(a) * np.cos(a)) / 2)


def _inputs(p, b, e, mu):
    if any(np.iscomplexobj(value) for value in (p, b, e, mu)):
        raise ValueError("Only real standing waves are supported")
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (p, b, e, mu)))
    p, _, e, mu = arrays
    if not all(np.isfinite(a).all() for a in arrays) or np.any((p <= 0) | (mu <= 0) | (e < 0)):
        raise ValueError("Require p, mu > 0, e >= 0 and finite coefficients")
    return arrays


def jenkins(p, b, e, mu):
    """单滑块 / Return Nc, Tc and -Ts [N] for positive preload, possibly with lift-off."""
    p, b, e, mu = _inputs(p, b, e, mu)
    amplitude = abs(b)
    nc, tc, loss = b.copy(), e.copy(), np.zeros_like(e)
    # 无分离，两个滑移区间 / Two slips on a closed cycle. Offset may be nonzero in stick.
    slide = (amplitude <= p) & (e > mu * p)
    if np.any(slide):
        h, r, t = mu[slide] * p[slide], mu[slide] * amplitude[slide], e[slide]
        x = 1 - 2 * (h + r) / (t + r)
        y = 1 - 2 * (h - r) / (t - r)
        tc[slide] = ((t + r) * _arc(x) + (t - r) * _arc(y)) / np.pi
        area = 4 * (t - h) * (h * (t - h) + (h - r) * (h + r)) / ((t - r) * (t + r))
        loss[slide] = area / np.pi
    # 分离后切力归零 / Reflect the phase if b < 0. Recontact starts at zero shear.
    opening = amplitude > p
    if np.any(opening):
        a = -p[opening] / amplitude[opening]
        r, t = mu[opening] * amplitude[opening], e[opening]
        fraction = 2 * _arc(a) / np.pi
        nc[opening] = b[opening] * fraction
        x = 1 - 2 * r * (1 - a) / (t + r)
        tc[opening] = np.where(t <= r, t * fraction, (t + r) * _arc(x) / np.pi)
        loss[opening] = r * (1 - a) ** 2 * np.maximum(t - r, 0) / ((t + r) * np.pi)
    return nc, tc, loss


@lru_cache
def _rule(order):
    """u = 1 - width*cos²(v). Cluster nodes near both ends of 0 ≤ v ≤ π/2."""
    z, w = np.polynomial.legendre.leggauss(order)
    v = (1 + z) * np.pi / 4
    return np.cos(v) ** 2, w * np.pi / 4 * np.sin(2 * v)


def iwan(p, b, e, mu, order=16):
    """微滑假设 / Parallel sliders, μ(u) = 3μ(1-u²)/2, u uniform on [0,1]."""
    p, b, e, mu = _inputs(p, b, e, mu)
    peak = np.maximum(abs(b), p)
    closed = 2 * _arc(-p / peak) / np.pi
    # Integrate only where e > μ(u)*peak. Else each slider is elastic while closed.
    x = np.minimum(2 * e / (3 * mu * peak), 1)
    width = x / (1 + np.sqrt(1 - x))
    cos2, w = _rule(order)
    z = width[..., None] * cos2
    scale = 1.5 * z * (2 - z)
    local_mu = mu[..., None] * np.where(width[..., None] > 0, scale, 1)
    _, shear, loss = jenkins(p[..., None], b[..., None], e[..., None], local_mu)
    elastic = e * closed
    return b * closed, elastic + width * ((shear - elastic[..., None]) @ w), width * (loss @ w)
