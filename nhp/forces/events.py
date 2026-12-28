"""Phase-domain contact geometry shared by both Fourier force backends."""

import math

import numpy as np
from scipy.optimize import brentq


def _bounded_cuts(pairs, orders):
    """Bracket simple zeros with a curvature bound. Return None on uncertainty.

    On a cell of length d, |g−linear| ≤ M d²/8 and the derivative differs
    from the secant by at most M d/2, with M ≥ max |g''|. FFT values are
    only used to locate brackets. Brent still solves the original series.
    """
    a, b = pairs[1:].T
    amplitude = np.hypot(a, b)
    scale = abs(pairs[0, 0]) + amplitude.sum()
    curvature = (orders**2) @ amplitude
    if not (np.finfo(float).tiny < scale < np.inf and 0 < curvature < np.inf):
        return None
    margin = 32 * len(pairs) * math.ulp(scale)
    coeff = np.r_[pairs[0, 0], 0.5 * (a - 1j * b)]
    n = 1 << (4 * len(orders) - 1).bit_length()
    for level in range(7):
        step = math.tau / n
        values = np.fft.irfft(coeff, n, norm="forward")
        if not np.all(abs(values) > margin):
            # 端点近零、擦边和重根仍走驻点法。Do not classify a rounded zero.
            return None
        right = np.roll(values, -1)
        change = np.signbit(values) != np.signbit(right)
        bend = curvature * step**2
        definite = ~change & (np.minimum(abs(values), abs(right)) > margin + bend / 8)
        monotone = abs(values - right) > 2 * margin + bend / 2
        if np.all(definite | monotone):
            # Only retain endpoints of sign-changing cells and the periodic cut.
            i = np.flatnonzero(change)
            return np.unique(np.r_[0, i, i + 1, n]) * step
        if level == 6:
            # A few cells near grazing may need far smaller brackets than the rest.
            i = np.flatnonzero(change & monotone)
            fixed = np.r_[0, i, i + 1, n] * step
            uncertain = np.flatnonzero(~(definite | monotone))
            return _local_cuts(pairs, orders, fixed, step, uncertain, curvature, margin)
        n *= 2
    return None


def _local_cuts(pairs, orders, fixed, step, uncertain, curvature, margin):
    """Subdivide only unresolved cells. 局部曲率由中点二阶导数与三阶上界控制。"""
    if len(uncertain) > 32:
        return None
    a, b = pairs[1:].T
    third = orders**3 @ np.hypot(a, b)
    rounding = 32 * len(pairs) * math.ulp(curvature)
    brackets = [fixed]
    left = uncertain * step
    for _ in range(10):
        if len(left) > 64:
            return None
        middle = left + step / 2
        right = left + step
        angles = np.outer(np.r_[left, middle, right], orders)
        c, s = np.cos(angles), np.sin(angles)
        x, y, z = np.split(pairs[0, 0] + c @ a + s @ b, 3)
        if np.any(np.minimum(abs(x), abs(z)) <= margin):
            return None
        centers = slice(len(left), 2 * len(left))
        d2 = c[centers] @ (orders**2 * a) + s[centers] @ (orders**2 * b)
        bend = np.minimum(curvature, abs(d2) + rounding + third * step / 2) * step**2
        change = np.signbit(x) != np.signbit(z)
        definite = ~change & (np.minimum(abs(x), abs(z)) > margin + bend / 8)
        monotone = abs(x - z) > 2 * margin + bend / 2
        crossing = monotone & change
        brackets.extend([left[crossing], right[crossing]])
        split = ~(monotone | definite)
        if not split.any():
            return np.unique(np.concatenate(brackets))
        if np.any(abs(y[split]) <= margin):
            return None
        left = np.r_[left[split], middle[split]]
        step /= 2
    return None


def find_crossings(pairs, *, slip_rate=False):
    """Return phase cuts, crossing flags, and positive-window flags.

    高阶先用曲率界检查区间，不确定时保留驻点法。异号区间内用 Brent 法求根。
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
    # A cost crossover only. Near grazing or an ambiguous sign, retain the extrema search.
    cuts = _bounded_cuts(pairs, orders) if len(orders) >= 12 and pairs.dtype == np.float64 else None
    if cuts is None:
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
    return windows_from_cuts(phases, closed)


def windows_from_cuts(phases, closed):
    """Join contact windows around the periodic cut after find_crossings."""
    if np.all(closed):
        return [(0.0, math.tau)], True

    left, right = closed_spans(closed)
    starts, stops = phases[left].tolist(), phases[right].tolist()
    if closed[0] and closed[-1]:
        # 跨零相位的两段接触共享摩擦历史。Join them into one continuous contact window.
        return [*zip(starts[1:-1], stops[1:-1]), (starts[-1], stops[0] + math.tau)], False
    return list(zip(starts, stops)), False
