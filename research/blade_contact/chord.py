"""两切向 Jenkins 元件 / Exact sliding along a straight chord with affine Coulomb radius."""

import numpy as np


def _slide(x, y, dx, dy, r0, r1):
    """Start inside, predictor outside, nonzero chord and positive final radius."""
    # With u = s/(1-s), the exit condition is c*u² + 2*b*u - a = 0.
    # Take the outward root, including re-entry after an initially inward step.
    tx, ty = x + dx, y + dy
    a = np.maximum(0.0, r0**2 - x**2 - y**2)
    b = x * tx + y * ty - r0 * r1
    c = np.maximum(0.0, tx**2 + ty**2 - r1**2)
    root = np.sqrt(b * b + a * c)
    num = np.where(b < 0, root - b, a)
    den = np.where(b < 0, root - b + c, a + root + b)
    s = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    x, y = x + s * dx, y + s * dy
    radius = (1 - s) * r0 + s * r1

    # dφ/ds = -|ΔE| sin(φ)/R. Use the logarithmic mean to integrate 1/R.
    length = np.hypot(dx, dy)
    vx, vy = dx / length, dy / length
    delta = np.abs(radius - r1)
    integral = 1.0 / r1
    positive = radius > 0
    varying = positive & (delta > 0)
    small = np.minimum(radius, r1)[varying]
    integral[varying] = np.log1p(delta[varying] / small) / delta[varying]
    decay = np.exp(-length * (1 - s) * integral)

    # Half-angle coordinates avoid cancellation at φ close to ±π.
    along, across = x * vx + y * vy, y * vx - x * vy
    p = np.where(along >= 0, radius + along, across)
    q = np.where(along >= 0, across, radius - along) * decay
    # A vanishing initial radius and an outward predictor give slip along ΔE.
    p = np.where(positive, p, 1.0)
    q = np.where(positive, q, 0.0)
    norm = np.hypot(p, q)
    p, q = p / norm, q / norm
    co, si = p * p - q * q, 2 * p * q
    return r1 * (vx * co - vy * si), r1 * (vx * si + vy * co)


def cycle(elastic, limit, offset):
    """Advance all contacts one period. Initial offset refers to the last phase.

    最后采样点到首点也有一段弦。开弧首点半径为零，重置切向记忆。
    """
    force = np.empty_like(elastic, dtype=float)
    slipped = np.zeros(len(limit), dtype=bool)
    prev = elastic[:, :, -1]
    r0 = limit[:, -1]
    x, y = (prev + offset).T
    scale = np.minimum(1.0, r0 / np.maximum(np.hypot(x, y), 1e-100))
    x, y = x * scale, y * scale
    for i, r1 in enumerate(limit.T):
        now = elastic[:, :, i]
        dx, dy = (now - prev).T
        tx, ty = x + dx, y + dy
        length = np.hypot(tx, ty)
        # Static tangential motion under unloading only needs radial clipping.
        scale = np.minimum(1.0, r1 / np.maximum(length, 1e-100))
        fx, fy = tx * scale, ty * scale
        moving = (length > r1) & (r1 > 0) & ((dx != 0) | (dy != 0))
        if np.any(moving):
            fx[moving], fy[moving] = _slide(
                x[moving], y[moving], dx[moving], dy[moving], r0[moving], r1[moving]
            )
        slipped |= (length - r1 > 1e-9) & ((r1 > 0) | ((i > 0) & (r0 > 0)))
        force[:, 0, i], force[:, 1, i] = fx, fy
        prev, r0, x, y = now, r1, fx, fy
    return force, force[:, :, -1] - prev, slipped
