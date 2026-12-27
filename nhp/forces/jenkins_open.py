"""开闭接触连续参考 / Two-tangent reference with loss of normal contact.

Use a logarithmic phase coordinate only on sliding arcs. Recontact starts
a fresh history, including when a closed window wraps around phase zero.
"""

from math import cos, log, sin, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import expit

from .analytic.fourier import basis, interval_matrix, normal_moment, weights
from .events import closed_windows
from .jenkins_reference import (
    _EPS,
    _NODES,
    _WEIGHTS,
    ReferenceError,
    _History,
    _spectrum,
    _stationary,
)


class _Arc:
    def __init__(self, trial, mu, left, right, rtol, panels):
        self.a, self.b, self.length = left, right, right - left
        self.h = trial.shape[1] // 2
        self.keep = np.r_[0, 2 : 2 * self.h + 2]
        self.rtol = rtol
        self.step = min(0.5, 4 * tau / (max(panels, 16 * self.h) * self.length))
        self.q = trial.copy()
        self.q[0] *= mu
        # A constant tangential shift cancels when the slider restarts at E(a).
        self.q[1:, 0] = 0
        self.order = 1j * np.arange(1, self.h + 1)
        self.coeff = self.q[:, 1::2] - 1j * self.q[:, 2::2]
        self.rate = self.coeff * self.order
        self.guard = 256 * _EPS * np.max(np.sum(abs(self.q), axis=1))
        # At lift-off R(b)=0 exactly. A large normal load must not mask residual shear.
        self.shear_guard = 256 * _EPS * np.max(np.sum(abs(self.q[1:]), axis=1))
        self.ends = np.exp(np.array([left, right])[:, None] * self.order)
        dr, dx, dy = (self.rate @ self.ends.T).real
        if min(dr[0], -dr[1]) <= self.guard:
            raise ReferenceError("Unresolved grazing contact")
        # A fast local rotation can be stiff even in logarithmic phase.
        self.stiff = np.max(np.hypot(dx, dy) / abs(dr)) > 100
        self.spectrum = _spectrum(self.q)
        r, x, y = self.spectrum
        self.base = np.convolve(x, x) + np.convolve(y, y) - np.convolve(r, r)
        # Each omitted end contributes at most max|R′| ε²/(2π) per coefficient.
        self.eps = 0.04 * np.sqrt(rtol) * self.length / self.h
        self.bound = log((self.length - self.eps) / self.eps)
        self.slides = None  # Optional dense angular trajectories for the open-arc tangent.

    def values(self, t):
        return self.q[:, 0] + (self.coeff @ np.exp(t * self.order)).real

    def cuts(self, start, c):
        """Stationary cuts of |E+c|²−R² on the rest of this closed window."""
        poly = self.base.copy()
        poly[self.h : 3 * self.h + 1] += 2 * c @ self.spectrum[1:]
        critical = start + (_stationary(poly) - start) % tau
        times = np.r_[start, np.sort(critical[critical < self.b]), self.b]
        path = basis(times, self.h + 1)[:, self.keep] @ self.q.T
        path[-1, 0] = 0
        if start == self.a:
            path[0, 0] = 0
        gap = np.linalg.norm(path[:, 1:] + c, axis=1) - path[:, 0]
        return times, gap

    def entry(self, start, c):
        """Find the next outward crossing of |E+c|²−R² by stationary cuts."""
        times, gap = self.cuts(start, c)
        excess_mask = gap > self.guard
        excess_mask[-1] = gap[-1] > self.shear_guard
        outside = np.flatnonzero(excess_mask)
        if not len(outside):
            return self.b
        j = outside[0]
        inside = np.flatnonzero(gap[:j] < -self.guard)
        if not len(inside):
            raise ReferenceError("Unresolved stick-to-slip transition")

        def excess(t):
            r, x, y = self.values(t)
            if j == len(times) - 1 and self.b - t < self.length / 2:
                # Anchor at the known zero. Avoid subtracting two O(kn) Fourier sums.
                r = (self.coeff[0] @ (self.ends[1] * np.expm1((t - self.b) * self.order))).real
            return np.hypot(x + c[0], y + c[1]) - r

        root = brentq(excess, times[inside[-1]], times[j], xtol=1e-16)
        if self.b - root <= 8 * np.spacing(abs(self.b)):
            raise ReferenceError("Slip entry too close to lift-off to resolve")
        return root

    def start(self):
        """R(a)=0. Match tangential speed with the initial Coulomb radius rate."""
        dr, x, y = (self.rate @ self.ends[0]).real
        speed = np.hypot(x, y)
        if abs(speed - dr) <= self.guard:
            raise ReferenceError("Degenerate recontact speed")
        if speed < dr:
            return None
        u = np.array([x, y]) / speed
        # u(a)=E′/|E′|, φ′(a)=u⊥·E″/(|E′|+R′).
        _, ddx, ddy = ((self.rate * self.order) @ self.ends[0]).real
        slope = (u[0] * ddy - u[1] * ddx) / (speed + dr)
        return u, self.eps * slope

    def transformed(self, z):
        """z=log((θ−a)/(b−θ)). Evaluate R from its zero at the nearer endpoint."""
        frac = expit(-abs(z))
        offset = self.length * frac
        if isinstance(z, np.ndarray):  # Vectorized Gauss nodes for the variation.
            anchor = self.ends[(z >= 0).astype(int)].T
            angle = self.order[:, None] * np.where(z < 0, offset, -offset)
        else:
            anchor = self.ends[int(z >= 0)]
            angle = self.order * (offset if z < 0 else -offset)
        delta = anchor * np.expm1(angle)
        radius = (self.coeff[0] @ delta).real
        if (radius.min() if radius.ndim else radius) <= 0:
            raise ReferenceError("Nonpositive radius on a closed arc")
        rates = (self.rate @ (anchor + delta)).real
        return offset * (1 - frac) / radius, rates

    def limits(self, start):
        """Retain at least 1−1/256 of even a very late sliding segment."""
        z0 = -self.bound if start == self.a else log((start - self.a) / (self.b - start))
        width = min(self.eps, (self.b - start) / 256)
        return z0, log((self.length - width) / width)

    def slide(self, start, u, angle):
        frame = np.array([[u[0], -u[1]], [u[1], u[0]]])
        z0, end = self.limits(start)

        def rates(z, phi):
            ratio, (dr, x, y) = self.transformed(z)
            ux, uy = frame @ [cos(phi[0]), sin(phi[0])]
            radial = ux * x + uy * y
            return ratio * (ux * y - uy * x), radial - dr, -ratio * radial

        def release(z, phi):
            return rates(z, phi)[1]

        release.terminal = True
        release.direction = -1
        if release(z0, [angle]) <= 0:
            raise ReferenceError("No outward loading at sliding entry")
        solver = {"method": "DOP853"}
        if self.stiff:
            solver = {"method": "Radau", "jac": lambda z, phi: [[rates(z, phi)[2]]]}
        solution = solve_ivp(
            lambda z, phi: [rates(z, phi)[0]],
            (z0, end),
            [angle],
            **solver,
            rtol=self.rtol,
            atol=0.05 * self.rtol,
            max_step=self.step,
            dense_output=True,
            events=release,
        )
        if not solution.success or solution.t[-1] <= z0:
            raise ReferenceError("Unresolved sliding segment")

        # Integrate T=R u with dθ/dz, not with the logarithmic coordinate itself.
        half = np.diff(solution.t)[:, None] / 2
        z = (solution.t[:-1, None] + half * (1 + _NODES)).ravel()
        theta = self.a + self.length * expit(z)
        phi = solution.sol(z)[0]
        unit = frame @ np.array([np.cos(phi), np.sin(phi)])
        grid = basis(theta, self.h + 1)[:, self.keep]
        dr, dx, dy = self.q @ basis(theta, self.h + 1, 1)[:, self.keep].T
        loading = dx * unit[0] + dy * unit[1] - dr
        if np.min(loading) < -64 * self.rtol * self.h * np.max(abs(self.q)):
            raise ReferenceError("Missed release, refine sliding panels")
        weight = (half * _WEIGHTS).ravel() * self.length * expit(z) * expit(-z)
        radius = self.length * expit(z) * expit(-z) / self.transformed(z)[0]
        moment = (unit * (weight * radius)) @ grid * weights(self.h + 1)[self.keep]
        stop = self.a + self.length * expit(solution.t[-1]) if solution.status else self.b
        if self.slides is not None:
            self.slides.append((start, stop, frame, solution))
        if solution.status == 0:
            return self.b, None, moment
        phi = solution.y[0, -1]
        r, x, y = self.values(stop)
        c = r * (frame @ [cos(phi), sin(phi)]) - [x, y]
        return stop, c, moment

    def integrate(self):
        """Start each closed window independently. 起止两端切力皆为零。"""
        moment = np.zeros_like(self.q[1:])
        t = self.a
        c = -self.values(t)[1:]
        first = self.start()
        slipped = False
        for _ in range(16 * (self.h + 1)):
            if first is not None:
                u, angle = first
                first = None
            else:
                stop = self.entry(t, c)
                stick = self.q[1:].copy()
                stick[:, 0] += c
                matrix = interval_matrix(self.h + 1, t, stop)[np.ix_(self.keep, self.keep)]
                moment += stick @ matrix.T
                t = stop
                if t == self.b:
                    return moment, slipped
                trial = self.values(t)[1:] + c
                u, angle = trial / np.linalg.norm(trial), 0.0
            t, c, part = self.slide(t, u, angle)
            moment += part
            slipped = True
            if t == self.b:
                return moment, slipped
        raise ReferenceError("Too many slip transitions on one contact window")


def _point(point, law, rtol, panels, *, arcs=None, arc_type=_Arc, history_type=_History):
    trial = point.copy()
    trial[0, 0] += law.preload
    normal = trial[0]
    h = len(normal) // 2
    keep = np.r_[0, 2 : 2 * h + 2]
    angles = _stationary(_spectrum(normal))
    value = basis(angles, h + 1)[:, keep] @ normal
    rate = basis(angles, h + 1, 1)[:, keep] @ normal
    margin = 128 * _EPS * np.sum(abs(normal))
    if not np.any(normal) or np.any((abs(value) <= margin) & (abs(rate) <= margin)):
        raise ReferenceError("Grazing normal contact")
    pairs = np.insert(normal, 1, 0.0).reshape(-1, 2)
    windows, whole = closed_windows(pairs)
    force = np.zeros_like(point)
    slipped, defect = False, 0.0
    if whole:
        if arcs is not None:
            raise ReferenceError("Open tangent requires a nonempty separation interval")
        force[0] = point[0]
        if law.mu:
            force[1:], slipped, defect = history_type(point, law, rtol, panels).solve()
        return force, 0.0, slipped, defect

    opened = 1 - sum(b - a for a, b in windows) / tau
    for a, b in windows:
        panel = interval_matrix(h + 1, a, b)
        force[0] += normal_moment(panel, pairs.ravel(), a, b, pairs)[keep]
        arc = None
        if law.mu:
            arc = arc_type(trial, law.mu, a, b, rtol, panels)
            if arcs is not None:
                arc.slides = []
            shear, slip = arc.integrate()
            force[1:] += shear
            slipped |= slip
        if arcs is not None:
            arcs.append((panel[np.ix_(keep, keep)], arc))
    force[0, 0] -= law.preload
    return force, opened, slipped, defect


def _validated(q, rtol, panels):
    if not np.isrealobj(q):
        raise ValueError("Expected real coefficient pairs")
    q = np.asarray(q, dtype=float)
    if q.ndim != 3 or q.shape[1] != 3 or q.shape[2] % 2 != 1 or not np.isfinite(q).all():
        raise ValueError("Expected finite (points, 3, 1+2H) force coefficients")
    if not 1e-13 <= rtol <= 1e-4 or type(panels) is not int or panels < 4:
        raise ValueError("Use 1e-13 <= rtol <= 1e-4 and at least four panels")
    return q


def reference(q, law, *, rtol=1e-10, panels=64):
    """Continuous two-tangent projection, allowing separation and recontact.

    Same (points, 3, 1+2H) force units and four outputs as jenkins.project.
    The closure gap is zero by construction after an open interval. It does
    not measure quadrature error. Refine rtol and panels independently.
    """
    return _project(q, law, rtol, panels, _Arc, _History)


def _project(q, law, rtol, panels, arc_type, history_type):
    """Shared normal events and output convention. Only angular propagation changes."""
    q = _validated(q, rtol, panels)
    force = np.empty_like(q)
    opened, slipped, defect = np.zeros(len(q)), np.zeros(len(q), bool), np.zeros(len(q))
    for i, point in enumerate(q):
        try:
            force[i], opened[i], slipped[i], defect[i] = _point(
                point, law, rtol, panels, arc_type=arc_type, history_type=history_type
            )
        except ReferenceError as error:
            raise ReferenceError(f"Point {i}: {error}") from error
    return force, opened, slipped, defect
