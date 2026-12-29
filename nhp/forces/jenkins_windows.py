"""Certified simple normal events for a batch of first-harmonic-dominated contacts."""

from math import tau

import numpy as np


def single_windows(normal, tol):
    """Map row indices to the start and end of the single positive normal interval.

    Input rows use [DC, cosine1, sine1, ...] in force units. Missing rows must
    go to the stationary-point solver, including any near-grazing or multiple arcs.
    The two returned angles follow windows_from_cuts, with a wrap across 2π
    represented by an end above 2π.
    """
    # Let N = P + A cos(θ−φ) + R, |R| ≤ B, |R'| ≤ D. If |P|+B+t < A,
    # N has opposite signs at φ and φ+π. Wherever |N| ≤ t, the fundamental
    # derivative magnitude is at least sqrt(A²−(|P|+B+t)²). Dominating D+t
    # proves all crossings in each half have the same orientation, so there
    # is exactly one per half and no grazing at the caller's tolerance.
    h = normal.shape[1] // 2
    if not 2 <= h < 64 or not len(normal):
        return {}
    scale = np.max(np.abs(normal), axis=1)
    rows = np.flatnonzero((scale > tol) & np.isfinite(scale))
    if not len(rows):
        return {}
    x = normal[rows] / scale[rows, None]
    k = np.arange(1, h + 1)
    amps = np.hypot(x[:, 1::2], x[:, 2::2])
    a = amps[:, 0]
    eps = np.finfo(float).eps
    # Include trig and argument rounding for angles up to 4π in the postcheck.
    rounding = 16 * eps * (abs(x[:, 0]) + amps @ (1 + 2 * tau * k))
    t = tol[rows] / scale[rows] + rounding
    c = abs(x[:, 0]) + amps[:, 1:].sum(axis=1) + t
    lower = np.sqrt(np.maximum(0.0, (a - c) * (a + c))) - amps[:, 1:] @ k[1:]
    ok = (c < a) & (lower > t) & (rounding < 1e-12 * lower)
    if not np.any(ok):
        return {}

    rows, x, lower, rounding = rows[ok], x[ok], lower[ok], rounding[ok]
    cosine, sine = x[:, None, 1::2], x[:, None, 2::2]
    centre = np.arctan2(x[:, 2], x[:, 1])
    half = np.arccos(-x[:, 0] / a[ok])
    roots = centre[:, None] + half[:, None] * [-1, 1]

    # Polish both guesses in parallel. Newton is only a candidate generator.
    # Canonicalize first, then demand small residuals and the expected signs.
    def evaluate(angles):
        arg = angles[..., None] * k
        co, si = np.cos(arg), np.sin(arg)
        value = x[:, :1] + (cosine * co + sine * si).sum(axis=2)
        return value, (sine * co - cosine * si) @ k

    for _ in range(7):
        value, slope = evaluate(roots)
        change = np.divide(value, slope, out=np.zeros_like(value), where=abs(slope) > eps)
        roots -= np.clip(change, -1.0, 1.0)

    roots %= tau
    roots[:, 1] += tau * (roots[:, 1] < roots[:, 0])
    value, slope = evaluate(roots)
    left, right = roots.T
    gap = np.max(abs(value), axis=1)
    # Preserve the original cut convention near θ = 0. Reject uncertain
    # phases instead of perturbing arc endpoints or clipping their derivatives.
    keep = (
        (slope[:, 0] > 0)
        & (slope[:, 1] < 0)
        & (gap <= 2e-14 * lower)
        & (gap + rounding < 1e-12 * lower)
        & (gap <= t[ok])
        & (left < right)
        & (np.min(abs((roots + np.pi) % tau - np.pi), axis=1) > 1e-10)
    )
    return {i: (u, v) for i, u, v in zip(rows[keep], left[keep], right[keep])}
