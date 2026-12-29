"""A well-conditioned local chart for one short pulse or one short opening.

Used only by Gap and DoubleGap with H >= 2. Keep the event solver for general
multi-window orbits. The two backends share geometry but differentiate separately.
"""

import math
from decimal import Decimal, localcontext

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .analytic.fourier import weights
from .gap_first import geometry

NODES, QUADRATURE = roots_legendre(16)


def _extremum(pairs, gap, side, precision=80):
    """Find the extremal unit phasor, never rounding the DC subtraction first."""
    with localcontext(prec=precision):
        dc = Decimal(float(pairs[0, 0])) - Decimal(float(gap))
        series = [(Decimal(float(a)), Decimal(float(b))) for a, b in pairs[1:]]
        a, b = series[0]
        radius = (a * a + b * b).sqrt()
        u, v = side * a / radius, side * b / radius
        for _ in range(40):
            c, s = Decimal(1), Decimal(0)
            value, slope, curvature = dc, Decimal(0), Decimal(0)
            for h, (a, b) in enumerate(series, 1):
                c, s = u * c - v * s, v * c + u * s
                wave = a * c + b * s
                value += wave
                slope += h * (b * c - a * s)
                curvature -= h * h * wave
            step = -slope / curvature
            if abs(step) < Decimal(10) ** -(precision // 2):
                # Retry a possible tangency well beyond the binary64 exponent range.
                if abs(value) < radius * Decimal(10) ** (20 - precision):
                    if precision == 80:
                        return _extremum(pairs, gap, side, precision=380)
                    value = Decimal(0)
                return complex(float(u), float(v)), float(value)
            # Rotation by atan(step) agrees with the Newton step to second order.
            norm = (1 + step * step).sqrt()
            u, v = (u - step * v) / norm, (v + step * u) / norm
    raise ArithmeticError("Short-arc stationary phase did not converge")


def local_terms(angle, sin, where):
    """cos(z) - 1 and sin(z) - z without subtracting the dominant linear term."""
    square = angle * angle
    factor = -1 / 6 + square * (1 / 120 + square * (-1 / 5040 + square / 362880))
    odd = where(abs(angle) < 0.05, angle * square * factor, sin(angle) - angle)
    return -2 * sin(angle / 2) ** 2, odd


def short_arc(pairs, gap, sign):
    """Return None to use the ordinary event path; never drop a small nonzero tail.

    S2 = sum_{h>=2} h^2 R_h <= R_1/4 implies S1 <= R_1/8. Any extremum is
    within asin(1/8) of a fundamental extremum, and x'' cannot change sign
    in either neighborhood. Thus exactly one maximum and one minimum persist.
    """
    if len(pairs) <= 2 or not sign:
        return None
    dc = float(pairs[0, 0])
    a, b = map(float, pairs[1])
    radius = math.hypot(a, b)
    mean = dc - float(gap)
    if not radius or not math.isfinite(radius):
        return None
    # S2 >= 4 sum_{h>=2} R_h, so most ordinary orbits can exit before the tail norm.
    if abs(radius - abs(mean)) > (1 / 16 + 1e-4) * radius:
        return None
    tail = np.hypot(*pairs[2:].T)
    bound = tail.sum()
    if bound > radius / 16 or abs(radius - abs(mean)) > bound + 1e-4 * radius:
        return None
    orders = np.arange(2, len(pairs), dtype=float)
    if orders**2 @ tail > radius / 4:
        return None
    complement = sign * mean > 0
    side = int(-sign if complement else sign)
    if bound:
        # A lower bound on the maximum usually rejects ordinary contacts
        # without high precision. Evaluate at the fundamental crest and
        # maximize its supporting parabola with |x''| <= 1.25 R_1.
        angle = math.atan2(side * b, side * a) * orders
        c, s = np.cos(angle), np.sin(angle)
        x, y = pairs[2:].T
        start = radius - abs(mean) + side * (c @ x + s @ y)
        slope = orders @ (c * y - s * x)
        if start + (slope / radius) * slope / 2.5 > 1.01e-4 * radius:
            return None
        center, value = _extremum(pairs, gap, side)
    else:
        _, _, height = geometry(dc, a, b, gap, sign)
        center, value = side * complex(a, b) / radius, side * height
    if side * value > 1e-4 * radius:
        return None
    if side * value > 0 and (len(pairs) - 1) * math.sqrt(abs(value) / radius) > 1:
        # Keep the quadrature cost bounded and resolve all products up to 2H.
        return None
    return _ShortArc(pairs, gap, sign, complement, center, value)


class _ShortArc:
    def __init__(self, pairs, gap, sign, complement, center, value):
        self.complement = complement
        self.weights = weights(len(pairs))
        self.center = center
        self.value = value
        self.pairs = pairs
        self.gap = gap
        self.side = -sign if complement else sign
        self.order = np.arange(len(pairs), dtype=float)
        self.frame = np.cumprod(np.r_[1.0, np.full(len(pairs) - 1, center)])
        shifted = (pairs[:, 0] + 1j * pairs[:, 1]) * self.frame.conj()
        shifted[0] = 0
        self.a, self.b = shifted.real, shifted.imag
        self.ends = np.empty(0)
        self.crossings = np.empty((0, pairs.size))
        self.boundary = np.empty((pairs.size, 0))
        self.grid = self.crossings
        self.projection = self.boundary
        self.profile = np.zeros(pairs.size)
        if self.side * value > 0:
            self._panel(sign)
        if complement:
            # Remove a large rigid offset before applying the tiny correction.
            penetration = pairs.flatten()
            penetration[0] -= gap
            penetration[1] = 0
            self.profile = penetration - self.profile

    def _penetration(self, t):
        # At the extremum sum h B_h = 0. Leave out this linear term exactly.
        even, odd = local_terms(t * self.order, np.sin, np.where)
        return self.value + even @ self.a + odd @ self.b

    def _basis(self, angles):
        modes = self.frame * np.exp(1j * angles)
        return np.stack((modes.real, modes.imag), axis=-1).reshape(len(angles), -1)

    def _panel(self, sign):
        scale = math.sqrt(2 * self.value / (self.order**2 @ self.a))

        def height(z):
            return self._penetration(z * scale) / self.value

        # Root distances are O(1) in the scaled coordinate even at grazing.
        self.ends = scale * np.array(
            [brentq(height, -2, 0, xtol=1e-15), brentq(height, 0, 2, xtol=1e-15)]
        )
        half = (self.ends[1] - self.ends[0]) / 2
        points = self.ends.mean() + half * NODES
        self.grid = self._basis(points[:, None] * self.order)
        weight = self.weights[:, None]
        self.projection = weight * self.grid.T * (half * QUADRATURE)
        self.profile = self.projection @ self._penetration(points[:, None])
        angles = self.ends[:, None] * self.order
        self.crossings = self._basis(angles)
        even = -2 * np.sin(angles / 2) ** 2
        slope = even @ (self.order * self.b) - np.sin(angles) @ (self.order * self.a)
        self.boundary = weight * self.crossings.T * (sign / np.abs(slope))

    def __matmul__(self, v):
        y = self.projection @ (self.grid @ v)
        if self.complement:
            y = v - y
            y[1] = 0
        return y

    def matrix(self):
        matrix = self.projection @ self.grid
        if self.complement:
            matrix = np.eye(len(matrix)) - matrix
            matrix[1, 1] = 0
        return matrix

    def intervals(self):
        if not len(self.ends):
            return [(0.0, math.tau)] if self.complement else []
        a, b = self.pairs[1:].T
        if math.fsum((self.pairs[0, 0], -self.gap, *a)) == 0:
            # An endpoint is exactly on the periodic cut.
            length = self.ends[1] - self.ends[0]
            if self.side * (self.order[1:] @ b) > 0:
                left, right = 0.0, length
            else:
                left, right = -length, 0.0
        else:
            left, right = math.atan2(self.center.imag, self.center.real) + self.ends
        if right <= 0:
            left += math.tau
            right += math.tau
        if left < 0:
            panels = [(0.0, right), (math.tau + left, math.tau)]
        else:
            panels = [(left, right)]
        if self.complement:
            edges = [0.0, *np.ravel(panels), math.tau]
            panels = zip(edges[::2], edges[1::2], strict=True)
        return [(a, b) for a, b in panels if a < b]
