"""Phase-domain contact geometry shared by both Fourier force backends."""

import math

import numpy as np
from scipy.optimize import brentq


def find_crossings(pairs, *, slip_rate=False):
    """Return phase cuts, crossing flags, and positive-window flags.

    先用 g′(θ) = 0 的候选相位划分区间，再用 Brent 法求异号区间内的 g(θ) = 0。
    Candidate stationary phases of g bracket sign changes of g(θ) = 0.
    A fixed cut can subdivide an interval without changing its contact state.
    """
    orders = np.arange(1, len(pairs))
    a, b = pairs[1:].T

    def series_value(phase):
        # Use exactly the same value at the two copies of the period boundary.
        phase = 0.0 if phase == math.tau else phase
        argument = phase * orders
        return pairs[0, 0] + np.cos(argument) @ a + np.sin(argument) @ b

    derivative = 0.5j * orders * (a - 1j * b)
    if not np.any(derivative):
        return np.array([0.0, math.tau]), np.array([False, False]), np.array([pairs[0, 0] > 0])
    scale = np.max(np.abs(derivative))
    last = np.flatnonzero(np.abs(derivative) > 4 * np.finfo(float).eps * scale)[-1]
    derivative = derivative[: last + 1]
    polynomial = np.r_[derivative[::-1], 0, derivative.conj()] / scale
    # 令 z = exp(iθ)，将 g′(θ) 写成多项式。重根可能数值偏离单位圆，仍保留其相角。
    # Convert g′(θ) to a polynomial in z = exp(iθ) and keep root angles as cuts.
    # A repeated unit root can drift radially. Extra cuts preserve the integral.
    angles = np.angle(np.roots(polynomial)) % math.tau
    angles = np.sort(np.r_[0.0, angles[angles < math.tau]])
    angles = angles[np.r_[True, np.diff(angles) > 1e-12]]
    cuts = np.r_[angles, math.tau]

    values = np.array([series_value(t) for t in cuts])
    if slip_rate:
        # 平坦换向处，重根会分裂成一簇无法稳定判号的驻点。保留两侧的可靠括区。
        # A flat reversal can split into several cuts with roundoff-sized rates.
        # Bracket it once, without filtering thin normal-contact windows.
        reliable = abs(values) > 8 * np.finfo(float).eps * np.abs(pairs).sum()
        reliable[[0, -1]] = True
        cuts, values = cuts[reliable], values[reliable]
    crossing_at_cut = np.zeros(len(cuts), dtype=bool)
    midpoints = (cuts[:-1] + cuts[1:]) / 2
    for index in np.flatnonzero(values[:-1] == 0):
        # 异号才算穿越，擦边保留为固定分割点。Opposite signs identify a true crossing.
        if slip_rate:  # Only the fixed period boundary can still be exactly zero.
            before, after = values[-2], values[1]
        else:
            before = series_value(midpoints[index - 1])
            after = series_value(midpoints[index])
        crossing_at_cut[index] = before < 0 < after or after < 0 < before
    crossing_at_cut[-1] = crossing_at_cut[0]

    phases, moving = [cuts[0]], [crossing_at_cut[0]]
    for index, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
        before, after = values[index : index + 2]
        if before != 0 and after != 0 and np.signbit(before) != np.signbit(after):
            phases.append(brentq(series_value, left, right, xtol=5e-15))
            moving.append(True)
        phases.append(right)
        moving.append(crossing_at_cut[index + 1])
    closed = [series_value((left + right) / 2) > 0 for left, right in zip(phases[:-1], phases[1:])]
    return np.asarray(phases), np.asarray(moving), np.asarray(closed)


def closed_spans(closed):
    """Return the first and last phase-cut index of each closed window."""
    edges = np.flatnonzero(np.diff(np.r_[False, closed, False]))
    return edges[::2], edges[1::2]


def closed_windows(normal_pairs):
    """Return closed windows and whether contact lasts the entire period."""
    # |N(θ) − N₀| ≤ Σ hypot(aₕ, bₕ). 擦边与不确定情形仍逐根定位。
    # Only skip the root search when the entire cycle has a definite sign.
    dc = float(normal_pairs[0, 0])
    radius = float(np.hypot(*normal_pairs[1:].T, dtype=np.float64).sum())
    margin = 16 * len(normal_pairs) * math.ulp(max(abs(dc), radius))
    if abs(dc) > radius + margin:
        return ([(0.0, math.tau)], True) if dc > 0 else ([], False)

    phases, _, closed = find_crossings(normal_pairs)
    if np.all(closed):
        return [(0.0, math.tau)], True

    left, right = closed_spans(closed)
    starts, stops = phases[left].tolist(), phases[right].tolist()
    if closed[0] and closed[-1]:
        # 跨零相位的两段接触共享摩擦历史。Join them into one continuous contact window.
        return [*zip(starts[1:-1], stops[1:-1]), (starts[-1], stops[0] + math.tau)], False
    return list(zip(starts, stops)), False
