"""Petrov & Ewins (2003), regularized asperity ODE on prescribed paths."""

from math import cos, hypot, pi, sin

import numpy as np
from scipy.optimize import brentq


def asperity_force(time, displacement, normal, stiffness, mu, *, c=1000.0, orientation=None):
    """Integrate a 1D or planar tip with scalar k(t) and zero initial shear.

    坐标按 (时间步, 方向) 排列。orientation 为可选的各向异性摩擦轴角 φ。
    Solve for elastic deformation, which also accounts for the k̇/k term
    in the force ODE. Inputs are sampled at the end of each implicit step.
    """
    t, u = np.asarray(time, float), np.asarray(displacement, float)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("time must be strictly increasing")
    if u.shape not in ((len(t), 1), (len(t), 2)):
        raise ValueError("expected a (time, 1 or 2) displacement history")
    n, k, coefficient = [
        np.broadcast_to(np.asarray(a, float), t.shape) for a in (normal, stiffness, mu)
    ]
    if not all(np.isfinite(a).all() for a in (t, u, n, k, coefficient, c)):
        raise ValueError("all inputs must be finite")
    if np.any(k <= 0) or np.any(coefficient < 0) or c <= 0:
        raise ValueError("require positive stiffness and c, nonnegative mu")
    if orientation is not None and (u.shape[1] != 2 or not np.isfinite(orientation)):
        raise ValueError("orientation requires planar motion and a finite angle")

    f = np.zeros_like(u)
    for i, dt in enumerate(np.diff(t), 1):
        limit = coefficient[i] * n[i]
        if limit <= 0:  # Separation resets the elastic history.
            continue
        trial = k[i] * (f[i - 1] / k[i - 1] + u[i] - u[i - 1])
        radius = hypot(*trial)
        if radius == 0:
            continue
        direction = trial / radius
        if orientation is not None:
            sx, sy = direction
            limit *= 1 - 0.5 * (sy * cos(orientation) - sx * sin(orientation))

        # s=|f|/limit. 乘以 cos(πs/2) 消除 tan 在边界处的奇性。
        scale = k[i] * dt / c

        def balance(s):
            return (
                (radius - limit * s) * cos(pi * s / 2) - scale * sin(pi * s / 2)
                if s < 1
                else -scale
            )

        f[i] = limit * brentq(balance, 0.0, 1.0, xtol=1e-14) * direction
    return f
