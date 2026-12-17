"""固定频率下的匀速滑移与周期振动 / Jenkins slider with a drifting base."""

from math import tau

import numpy as np
from scipy.optimize import brentq

from .analytic.fourier import basis, interval_matrix, weights
from .events import find_crossings


def _ramp(nh, left, right):
    """Projection of θ − left on a stick interval, including its mean."""
    width = right - left
    h = np.arange(1, nh)
    phase = np.exp(1j * h * right)
    integral = phase * (-1j * h * width - np.expm1(-1j * h * width)) / h**2
    moment = np.empty((nh, 2))
    moment[0] = width**2 / 2, 0.0
    moment[1:, 0], moment[1:, 1] = integral.real, integral.imag
    return weights(nh) * moment.ravel()


def drifting_slider(q, drift, stiffness, limit):
    """Return Fourier shear and its fixed-drift tangent for y = Bq + drift·θ.

    q 为一维 [a₀, 0, a₁, b₁, …]，drift = v/ω。仅适用于恒法载与固定频率。
    The tangent is piecewise smooth. Frequency continuation must also include
    the derivative with respect to drift. No assumption of periodic y is made.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or not q.size or q.size % 2 or q[1] != 0:
        raise ValueError("expected [a0, 0, a1, b1, ...]")
    if not np.isfinite(np.r_[q, drift, stiffness, limit]).all() or stiffness <= 0 or limit < 0:
        raise ValueError("finite inputs, positive stiffness and nonnegative limit required")
    nh = q.size // 2
    velocity = np.zeros((nh, 2))
    velocity[0, 0] = drift
    velocity[1:] = np.arange(1, nh)[:, None] * np.column_stack((q[3::2], -q[2::2]))
    cuts, moving, _ = find_crossings(velocity)
    turns = np.r_[0.0, cuts[1:-1][moving[1:-1]], tau]
    B = basis(turns, nh)
    B[-1] = B[0]
    y = B @ q + drift * turns

    def trial(i, state):
        force, tangent = state
        return (force + stiffness * (y[i + 1] - y[i]), tangent + stiffness * (B[i + 1] - B[i]))

    def saturated(force):
        return np.copysign(limit, force), np.zeros_like(q)

    # 周期映射为平移再限幅。零漂移全粘时取不动点区间的中点。
    # For positive drift the upper bound maps directly to a fixed point.
    def cycle(sign):
        state = saturated(sign)
        for i in range(len(turns) - 1):
            state = trial(i, state)
            if abs(state[0]) >= limit:
                state = saturated(state[0])
        return state

    if drift == 0:
        state = tuple((a + b) / 2 for a, b in zip(cycle(1), cycle(-1)))
    else:
        state = cycle(drift)

    shear = np.zeros_like(q)
    jac = np.zeros((q.size, q.size))
    for i, (left, right) in enumerate(zip(turns[:-1], turns[1:])):
        force, tangent = state
        state = trial(i, state)
        end = right
        if abs(state[0]) >= limit:
            trial_force = state[0] - np.copysign(limit, state[0])
            state = saturated(state[0])
            bound = state[0]

            def gap(t):
                if t == left:
                    return force - bound
                if t == right:
                    return trial_force
                return force - bound + stiffness * (basis(t, nh) @ q + drift * t - y[i])

            end = left if force == bound else brentq(gap, left, right)
            shear += bound * interval_matrix(nh, end, right)[:, 0]
        if end > left:
            # 连续的切换力使移动端点项相消。At a reversal y′ = 0.
            moment = interval_matrix(nh, left, end)
            shear += moment[:, 0] * (force - stiffness * y[i])
            shear += stiffness * (moment @ q + drift * (_ramp(nh, left, end) + left * moment[:, 0]))
            jac += stiffness * moment + np.outer(moment[:, 0], tangent - stiffness * B[i])
    return shear, jac
