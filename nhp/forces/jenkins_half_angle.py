"""双切向连续力实验 / Transport a half-angle vector instead of integrating slip angle.

This force-only experiment shares contact windows, static friction and periodic
shooting with jenkins_open. Keep the adaptive angle ODE as an independent check.
"""

from math import cos, log, sin, tau

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.optimize import brentq
from scipy.special import expit

from .analytic.fourier import basis, weights
from .jenkins_open import _Arc, _project
from .jenkins_quadrature import _PREFIX
from .jenkins_reference import _NODES, _WEIGHTS, ReferenceError, _History

_N = len(_NODES)
_DENSE = legvander(np.r_[-1.0, _NODES], _N)
_MAX_PANELS = 16384
_MAX_CHANGE = 2.5


def _lift(u):
    """Use the larger component to keep either axial direction exact."""
    x, y = u
    a = np.sqrt((1 + abs(x)) / 2)
    return np.array([a, y / (2 * a)]) if x >= 0 else np.array([y / (2 * a), a])


def _direction(v):
    """The sign and norm of v are immaterial, even at a half-turn."""
    x, y = v[..., 0], v[..., 1]
    return np.stack([x * x - y * y, 2 * x * y], axis=-1) / (x * x + y * y)[..., None]


def _grid(rates, start, stop, step):
    """Bound variation of both the transfer and the Coulomb radius on each panel."""
    count = max(1, int(np.ceil((stop - start) / step)))
    if count > _MAX_PANELS:
        raise ReferenceError("Too many half-angle panels")
    t = np.linspace(start, stop, count + 1)
    for _ in range(5):
        half = np.diff(t) / 2
        z = t[:-1, None] + half[:, None] * (1 + _NODES)
        ratio, (dr, dx, dy) = rates(z.ravel())
        speed = ratio * (np.hypot(dx, dy) + abs(dr))
        size = 2 * half * speed.reshape(z.shape).max(axis=1)
        if not np.isfinite(size).all() or np.any(half <= 0):
            raise ReferenceError("Unresolved half-angle panel")
        if np.max(size) <= _MAX_CHANGE:
            return t, half, z, ratio, np.stack([dr, dx, dy], axis=1)
        # A coarse step can hide a sharp internal minimum of R. Recheck each subdivision.
        parts = np.clip(np.ceil(size / _MAX_CHANGE), 1, 16).astype(int)
        if parts.sum() > _MAX_PANELS:
            raise ReferenceError("Too many half-angle panels")
        index = np.repeat(np.arange(len(parts)), parts)
        offsets = np.arange(len(index)) - (np.cumsum(parts) - parts)[index]
        new = t[index] + 2 * half[index] * offsets / parts[index]
        t = np.r_[new, stop]
    raise ReferenceError("Unresolved half-angle grid")


def _matrices(half, ratio, velocity):
    """v′=A v with A=(J/2R)[[x,y],[y,−x]]. Solve two columns per Gauss panel."""
    x, y = velocity[:, 1], velocity[:, 2]
    a = (0.5 * ratio[:, None] * np.stack([x, y, y, -x], axis=1)).reshape(-1, _N, 2, 2)
    # Yᵢ=I+h Σⱼ Pᵢⱼ Aⱼ Yⱼ. Limit temporary storage for stiff contact.
    stage = np.empty_like(a)
    initial = np.tile(np.eye(2), (_N, 1))
    for start in range(0, len(a), 256):
        idx = slice(start, start + 256)
        scale = half[idx, None, None] * _PREFIX
        blocks = scale[:, :, None, :, None] * a[idx].transpose(0, 2, 1, 3)[:, None]
        matrix = np.eye(2 * _N) - blocks.reshape(-1, 2 * _N, 2 * _N)
        rhs = np.broadcast_to(initial, (len(matrix), 2 * _N, 2))
        stage[idx] = np.linalg.solve(matrix, rhs).reshape(-1, _N, 2, 2)
    transfer = np.eye(2) + half[:, None, None] * np.einsum("k,jkmn->jmn", _WEIGHTS, a @ stage)
    return stage, transfer


def _advance(rates, start, stop, step, u):
    """Locate the first unloading event and integrate only up to that phase."""
    if start >= stop:
        raise ReferenceError("Unresolved half-angle start")
    t, half, z, ratio, velocity = _grid(rates, start, stop, step)
    stage, transfer = _matrices(half, ratio, velocity)
    v = np.empty((len(t), 2))
    v[0] = _lift(u)
    norms = np.empty(len(half))
    for j, matrix in enumerate(transfer):
        raw = matrix @ v[j]
        norms[j] = np.hypot(*raw)
        v[j + 1] = raw / norms[j]  # 每步归一化，避免连续放大。Keep log growth separately.
    if not np.isfinite(v).all():
        raise ReferenceError("Singular half-angle transfer")
    nodes = (stage @ v[:-1, None, :, None])[..., 0]
    unit = _direction(nodes)
    rates_at_nodes = velocity.reshape(len(half), _N, 3)
    loading = (unit * rates_at_nodes[:, :, 1:]).sum(axis=2) - rates_at_nodes[:, :, 0]
    end = _direction(v[1:])
    dr, dx, dy = rates(t[1:])[1]
    last = end[:, 0] * dx + end[:, 1] * dy - dr
    # Include right ends to bracket a release between the last node and the next panel.
    roots = np.flatnonzero(np.column_stack([loading, last]) < 0)
    quadrature = half[:, None] * _WEIGHTS
    if not len(roots):
        return stop, end[-1], 2 * np.log(norms).sum(), z, unit, quadrature

    j, k = divmod(roots[0], _N + 1)
    # Integrating the degree-11 collocation derivative gives a degree-12 polynomial.
    polynomial = np.linalg.solve(_DENSE, np.vstack([v[j], nodes[j]]))

    def interpolate(point):
        xi = (point - t[j]) / half[j] - 1
        return legvander(xi, _N) @ polynomial

    def release(point):
        dr, dx, dy = rates(float(point))[1]
        x, y = _direction(interpolate(point)[0])
        return x * dx + y * dy - dr

    left = t[j] if k == 0 else z[j, k - 1]
    right = t[j + 1] if k == _N else z[j, k]
    if release(left) < 0 or release(right) > 0:
        raise ReferenceError("Unresolved half-angle unloading")
    stop = brentq(release, left, right, xtol=5e-15)
    if stop <= start:
        raise ReferenceError("Degenerate half-angle slip")
    raw = interpolate(stop)[0]
    growth = 2 * (np.log(norms[:j]).sum() + log(np.linalg.norm(raw)))
    # Reproject on the shortened last panel. No weight from the following sticking arc.
    width = (stop - t[j]) / 2
    z[j] = t[j] + width * (1 + _NODES)
    unit[j] = _direction(interpolate(z[j]))
    quadrature[j] = width * _WEIGHTS
    return stop, _direction(raw), growth, z[: j + 1], unit[: j + 1], quadrature[: j + 1]


def _moment(obj, phase, unit, weight, *, radius=None):
    grid = basis(phase.ravel(), obj.h + 1)[:, obj.keep]
    factor = weight.ravel() * (grid @ obj.q[0] if radius is None else radius)
    return (unit.reshape(-1, 2).T * factor) @ grid * weights(obj.h + 1)[obj.keep]


class _OpenArc(_Arc):
    def slide(self, start, u, angle):
        z0, bound = self.limits(start)
        initial = u * cos(angle) + np.array([-u[1], u[0]]) * sin(angle)
        dr, x, y = self.transformed(z0)[1]
        if initial @ [x, y] <= dr:
            raise ReferenceError("No outward loading at sliding entry")
        end, direction, _, z, unit, weight = _advance(
            self.transformed, z0, bound, self.step, initial
        )
        theta = self.a + self.length * expit(z)
        weight *= self.length * expit(z) * expit(-z)
        radius = self.length * expit(z.ravel()) * expit(-z.ravel()) / self.transformed(z.ravel())[0]
        moment = _moment(self, theta, unit, weight, radius=radius)
        if end == bound:
            return self.b, None, moment
        stop = self.a + self.length * expit(end)
        r, x, y = self.values(stop)
        return stop, r * direction - [x, y], moment


class _ClosedHistory(_History):
    def rates(self, t):
        wave = np.exp(1j * np.outer(np.atleast_1d(t), self.orders))
        radius = self.q[0, 0] + (wave @ self.coeff[0]).real
        if radius.min() <= 0:
            raise ReferenceError("Nonpositive closed-contact radius")
        velocity = (self.rate @ wave.T).real
        if np.ndim(t) == 0:
            return 1 / radius[0], velocity[:, 0]
        return 1 / radius, velocity

    def slide(self, start, c, moment):
        initial = self.values(start)[1:] + c
        u = initial / np.linalg.norm(initial)
        end, direction, growth, t, unit, weight = _advance(self.rates, start, tau, self.step, u)
        r, x, y = self.values(end)
        # ∫ λ/R = 2 log|v_end| − log(R_end/R_start). Keep the shooting Jacobian.
        loss = growth - log(r / self.values(start)[0])
        if loss < -self.rtol:
            raise ReferenceError("Nonphysical sliding loss")
        if moment is not None:
            moment += _moment(self, t, unit, weight)
        change = np.exp(-loss) * np.outer([-direction[1], direction[0]], [-u[1], u[0]])
        return end, r * direction - [x, y], change


def project(q, law, *, rtol=1e-10, panels=64):
    """Experimental force-only projection in the same units as jenkins_open.reference.

    panels controls the angular transfer. rtol sets endpoint and shooting tolerances.
    Compare with a refined grid and the ODE reference before using a new contact regime.
    """
    return _project(q, law, rtol, panels, _OpenArc, _ClosedHistory)
