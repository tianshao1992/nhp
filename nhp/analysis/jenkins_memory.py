"""规定运动下的摩擦记忆 / One-period perturbations at a prescribed two-tangent joint.

The displacement is fixed. Neither the period map nor its observed rank is
a structural stability test. Use the coupled equations for that question.
"""

from dataclasses import dataclass
from math import tau

import numpy as np

from ..forces.analytic.fourier import basis, interval_matrix, weights
from ..forces.jenkins_open import _point, _validated
from ..forces.jenkins_quadrature import refine
from ..forces.jenkins_reference import (
    _NODES,
    _WEIGHTS,
    ReferenceError,
    _History,
    _spectrum,
    _stationary,
)


@dataclass(frozen=True)
class Memory:
    """δc_next = period @ δc, δT̂ = shear @ δc (two rows of real Fourier coefficients)."""

    state: str
    origin: float
    period: np.ndarray
    shear: np.ndarray
    loss: float | None

    @property
    def radius(self):
        return float(max(abs(np.linalg.eigvals(self.period))))

    def observed_rank(self, *, dc=True, component=None, tol=1e-9):
        """Rank of [C; C M] using the selected shear coefficients over two periods."""
        if component is not None and (type(component) is not int or component not in (0, 1)):
            raise ValueError("Use shear component 0 or 1")
        if not 0 < tol < np.inf:
            raise ValueError("Use one of the two shear components and a positive threshold")
        c = self.shear[:, 0 if dc else 1 :]
        if component is not None:
            c = c[component]
        c = c.reshape(-1, 2)
        return int(np.linalg.matrix_rank(np.vstack([c, c @ self.period]), tol=tol))


def _sliding(h):
    """Propagate only δc₀. There is no imposed change of q and no closure solve for δc₀."""
    first, final = h.slides[0][1].t[0], h.slides[-1][1].t[-1]
    # At a switch the admissible initial perturbations depend on one-sided conventions.
    if (first == 0) != (final == tau) or 0 < min(first, tau - final) < 8 * h.rtol:
        raise ReferenceError("Move the period cut away from a slip transition")
    matrix = np.eye(2)
    shear = np.zeros((2, len(h.keep), 2))
    weight = weights(h.h + 1)[h.keep]
    loss = last = 0.0

    def stick(left, right, c):
        if right <= left:
            return
        critical, _, excess = h.cuts(c, left)
        interior = (critical > left + 1e-8) & (critical < right - 1e-8)
        if np.any(excess[interior] >= -16 * h.guard):
            raise ReferenceError("Grazing within a sticking interval")
        moment = interval_matrix(h.h + 1, left, right)[h.keep, 0]
        shear[:] += matrix[:, None, :] * moment[None, :, None]

    for frame, path in h.slides:
        start, end = path.t[0], path.t[-1]
        r, x, y = h.values(start)
        stick(last, start, r * frame[:, 0] - [x, y])
        dr, dx, dy = (h.rate @ np.exp(1j * start * h.orders)).real
        if frame[:, 0] @ [dx, dy] - dr <= 16 * h.guard:
            raise ReferenceError("Non-transverse slip entry")
        # The radial part is removed at entry. The remaining scalar is R δφ.
        incoming = frame[:, 1] @ matrix
        # The angle may be smooth even when exp(−L) decays across a thin layer.
        edges = refine(path.t, np.diff(path.y[1]) / np.diff(path.t))
        half = np.diff(edges)[:, None] / 2
        t = (edges[:-1, None] + half * (1 + _NODES)).ravel()
        phi, decay = path.sol(t)
        transverse = frame @ np.array([-np.sin(phi), np.cos(phi)])
        w = (half * _WEIGHTS).ravel() * np.exp(-decay)
        moment = (transverse * w) @ h.grid(t) * weight
        shear += moment[:, :, None] * incoming

        angle, change = path.y[:, -1]
        u = frame @ [np.cos(angle), np.sin(angle)]
        tangent = np.array([-u[1], u[0]])
        r, x, y = h.values(end)
        if end < tau:
            phase = np.exp(1j * end * h.orders)
            velocity = (h.rate[1:] @ phase).real
            ddr, ddx, ddy = ((1j * h.orders * h.rate) @ phase).real
            rate = u @ [ddx, ddy] + (tangent @ velocity) ** 2 / r - ddr
            if rate >= -16 * h.guard:
                raise ReferenceError("Non-transverse slip release")
        matrix = np.exp(-change) * np.outer(tangent, incoming)
        loss += change
        last = end
        c = r * u - [x, y]
    stick(last, tau, c)
    return Memory("slip", 0.0, matrix, shear, float(loss))


def memory(point, law, *, rtol=None, panels=None):
    """One point (3,1+2H) in force units, with normal compression positive.

    Use continuous histories regardless of law.method. Positive pressure
    uses phase zero. After separation choose the period cut
    inside the open interval. Its zero matrices encode the absence of memory.
    """
    rtol = law.rtol if rtol is None else rtol
    panels = law.samples if panels is None else panels
    q = _validated(np.asarray(point)[None], rtol, panels)[0]
    if q.shape[1] < 3 or law.mu <= 0:
        raise ValueError("Require at least one harmonic and positive friction")
    normal = q[0].copy()
    normal[0] += law.preload
    t = np.r_[0.0, _stationary(_spectrum(normal))]
    value = basis(t, len(normal) // 2 + 1)[:, np.r_[0, 2 : len(normal) + 1]] @ normal
    shear = np.zeros((2, len(normal), 2))
    i = np.argmin(value)
    if value[i] < 0:
        # Check regularity and the actual loss of contact before declaring a reset.
        _, opened, _, _ = _point(q, law, rtol, panels)
        if not opened > 0:
            raise ReferenceError("Unresolved loss of contact")
        return Memory("reset", float(t[i]), np.zeros((2, 2)), shear, None)

    history = _History(q, law, rtol, panels)
    history.slides = []
    force, slip, _ = history.solve()
    if slip:
        return _sliding(history)
    c = force[:, 0] - history.q[1:, 0]
    if history.cuts(c)[2].max() >= -16 * history.guard:
        raise ReferenceError("Pure stick must have strict interior margin")
    shear[:, 0] = np.eye(2)
    return Memory("stick", 0.0, np.eye(2), shear, 0.0)
