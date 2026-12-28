"""持续贴合的周期传递实验 / Reuse half-angle transfers across periodic shooting.

Only the smooth, strictly positive pressure problem is supported. The default
continuous solver retains its independent angle ODE and does not import this file.
"""

from math import log, tau

import numpy as np
from scipy.optimize import brentq

from .jenkins_half_angle import _ClosedHistory, _direction, _grid, _lift, _matrices, _moment
from .jenkins_open import _validated
from .jenkins_reference import _NODES, _WEIGHTS, ReferenceError
from .jenkins_tangent import TangentError
from .jenkins_variation import _jacobian

# Degree-12 interpolation through the left endpoint and the twelve Gauss values.
_X = np.r_[-1.0, _NODES]
_W = 1.0 / np.prod(np.eye(len(_X)) + _X[:, None] - _X[None, :], axis=1)


def _interpolate(x, values):
    """Barycentric interpolation in one panel, with exact return at its nodes."""
    distance = x - _X
    nearest = np.argmin(abs(distance))
    if abs(distance[nearest]) < 1e-13:
        return values[nearest]
    weight = _W / distance
    return weight @ values / weight.sum()


def _check(m):
    """tr A=0 gives det U=1. Then ‖U‖²_F bounds the condition number κ₂(U)."""
    det = m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]
    if not (np.max(abs(det - 1)) < 1e-8 and np.max((m * m).sum(axis=(-2, -1))) < 128):
        raise ReferenceError("Ill-conditioned half-angle prefix")


class _Period:
    """U(θ) transports the lifted vector from phase zero, regardless of slip entry."""

    def __init__(self, history):
        self.rate, self.orders = history.rate, history.orders
        self.t, self.half, z, ratio, velocity = _grid(history.rates, 0.0, tau, history.step)
        stage, transfer = _matrices(self.half, ratio, velocity)

        # 不合并不同接触点。One set of prefixes per point, discarded before the next point.
        prefix = np.empty((len(self.t), 2, 2))
        prefix[0] = np.eye(2)
        for j, matrix in enumerate(transfer):
            prefix[j + 1] = matrix @ prefix[j]
            if np.max(abs(prefix[j + 1])) > 12:
                raise ReferenceError("Ill-conditioned half-angle prefix")
        nodes = stage @ prefix[:-1, None]
        self.local = np.concatenate([prefix[:-1, None], nodes], axis=1)
        self.samples = np.concatenate([nodes, prefix[1:, None]], axis=1).reshape(-1, 2, 2)
        _check(self.samples)
        self.events = np.column_stack([z, self.t[1:]]).ravel()
        self.rates = history.rates(self.events)[1]

    def release(self, start, u):
        """p=U(start)⁻¹ lift(u), then λ|v|² gives the sign without angle unwrapping."""
        j = np.searchsorted(self.t, start, side="right") - 1
        xi = (start - self.t[j]) / self.half[j] - 1
        matrix = _interpolate(xi, self.local[j].reshape(len(_X), 4)).reshape(2, 2)
        _check(matrix)
        p = np.linalg.solve(matrix, _lift(u))
        first = np.searchsorted(self.events, start, side="right")
        x, y = (self.samples[first:] @ p).T
        dr, dx, dy = self.rates[:, first:]
        loading = (x * x - y * y) * dx + 2 * x * y * dy - (x * x + y * y) * dr
        crossed = np.flatnonzero(loading < 0)
        if not len(crossed):
            stop, raw = tau, self.samples[-1] @ p
        else:
            index = first + crossed[0]
            j = index // len(_X)
            left = start if index == first else self.events[index - 1]
            right = self.events[index]
            values = self.local[j] @ p
            # A root callback can outlive this point. Do not capture the period matrices.
            origin, half = self.t[j], self.half[j]
            rate, orders = self.rate, self.orders

            def vector(theta):
                return _interpolate((theta - origin) / half - 1, values)

            def release(theta):
                dr, dx, dy = (rate @ np.exp(1j * theta * orders)).real
                x, y = vector(theta)
                return (x * x - y * y) * dx + 2 * x * y * dy - (x * x + y * y) * dr

            try:
                stop = brentq(release, left, right, xtol=5e-15)
            except ValueError as error:
                raise ReferenceError("Unresolved half-angle release") from error
            raw = vector(stop)
        return stop, _direction(raw), log(raw @ raw), p

    def directions(self, t, p):
        """Re-evaluate the direction on the actual, possibly shortened, slip panels."""
        j = np.searchsorted(self.t, t, side="right") - 1
        j = np.clip(j, 0, len(self.half) - 1)
        xi = (t - self.t[j]) / self.half[j] - 1
        distance = xi[:, None] - _X
        exact = abs(distance) < 1e-13
        weights = _W / np.where(exact, 1.0, distance)
        mask = exact.any(axis=1)
        weights[mask] = exact[mask]
        values = self.local @ p
        raw = (weights[:, None, :] @ values[j])[:, 0]
        # A scalar multiple, including its sign, does not change the physical direction.
        return _direction(raw)


class _Path:
    """Only record the accepted cycle. Expose relative angles to the existing variation."""

    def __init__(self, period, p, start, stop, direction, frame):
        self.period, self.p, self.frame = period, p, frame
        t = period.t
        self.t = np.r_[start, t[(t > start) & (t < stop)], stop]
        x, y = direction @ frame
        self.y = np.array([[0.0, np.arctan2(y, x)]])
        half = np.diff(self.t) / 2
        self.gauss = (self.t[:-1, None] + half[:, None] * (1 + _NODES)).ravel()
        self.unit = period.directions(self.gauss, p)
        self.weight = (half[:, None] * _WEIGHTS).ravel()

    def sol(self, t):
        u = self.unit if np.array_equal(t, self.gauss) else self.period.directions(t, self.p)
        x, y = (u @ self.frame).T
        return np.array([np.arctan2(y, x)])


class _Shooting(_ClosedHistory):
    period = None

    def slide(self, start, c, moment):
        if self.period is None:
            self.period = _Period(self)
        r0, x, y = self.values(start)
        u = c + [x, y]
        u /= np.linalg.norm(u)
        end, direction, growth, p = self.period.release(start, u)
        r, x, y = self.values(end)
        loss = growth - log(r / r0)
        if end <= start or loss < -self.rtol:
            raise ReferenceError("Unresolved half-angle slide")
        if moment is not None:
            frame = np.array([[u[0], -u[1]], [u[1], u[0]]])
            path = _Path(self.period, p, start, end, direction, frame)
            moment += _moment(self, path.gauss, path.unit, path.weight)
            self.slides.append((frame, path))
        change = np.exp(-loss) * np.outer([-direction[1], direction[0]], [-u[1], u[0]])
        return end, r * direction - [x, y], change


def project_and_tangent(q, law, *, rtol=None, panels=None, fallback=None):
    """Force, opening, slip, closure defect and dF/dq for positive normal contact.

    Input uses real force-scaled Fourier coefficients, before area weighting.
    panels controls collocation resolution, rtol controls periodic shooting.
    Use the standard continuous tangent for lift-off or ill-conditioned transfers.
    """
    if fallback is not None:
        raise ValueError("Periodic transfer requires an analytic tangent")
    rtol = law.rtol if rtol is None else rtol
    panels = law.samples if panels is None else panels
    q = _validated(q, rtol, panels)
    n, _, w = q.shape
    force = q.copy()
    slip = np.zeros(n, bool)
    defect = np.zeros(n)
    blocks = np.zeros((n, 3 * w, 3 * w))
    for i, point in enumerate(q):
        try:
            history = _Shooting(point, law, rtol, panels)
            if law.mu == 0:
                force[i, 1:] = 0
                blocks[i, :w, :w] = np.eye(w)
                continue
            history.slides = []
            force[i, 1:], slip[i], defect[i] = history.solve()
            blocks[i] = _jacobian(history, force[i, 1:], law.mu)
            history.period = history.slides = None
        except (TangentError, ReferenceError) as error:
            raise type(error)(f"Point {i}: {error}") from error
    return force, np.zeros(n), slip, defect, blocks
