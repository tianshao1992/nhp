"""双切向连续时间参考 / Event-driven check for strictly positive normal force.

No sampled return map is used. Angles increase with time. Inputs and outputs
have the same normalization and sign as jenkins.project.
"""

from math import cos, exp, sin, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, nnls, root
from scipy.special import roots_legendre

from .analytic.fourier import basis, interval_matrix, weights

_NODES, _WEIGHTS = roots_legendre(12)
_EPS = np.finfo(float).eps


class ReferenceError(ArithmeticError):
    """Unsupported contact or unresolved continuous history."""


def _spectrum(q):
    """Real pairs to complex Fourier coefficients, from −H to H."""
    coeff = (q[..., 1::2] - 1j * q[..., 2::2]) / 2
    return np.concatenate([coeff[..., ::-1].conj(), q[..., :1], coeff], axis=-1)


def _stationary(spectrum):
    """低阶三角多项式驻点。Keep all root angles to avoid losing split multiple roots."""
    h = len(spectrum) // 2
    derivative = spectrum * np.arange(-h, h + 1)
    active = np.flatnonzero(abs(derivative) > 8 * _EPS * np.max(abs(derivative)))
    if not len(active):
        return np.empty(0)
    roots = np.roots(derivative[active[0] : active[-1] + 1][::-1])
    return np.sort(np.angle(roots) % tau)


def _nearest(centers, radii, tol):
    """Closest feasible offset after a new disk excludes the previous optimum."""
    z, r = centers[-1], radii[-1]
    nearest = z * (1 - r / max(np.linalg.norm(z), tol))
    delta = centers[:-1] - z
    dist = np.linalg.norm(delta, axis=1)
    old = radii[:-1]
    if np.any(dist > r + old + tol):
        return None
    meet = (dist > tol) & (dist >= abs(r - old))
    d = dist[meet]
    direction = delta[meet] / d[:, None]
    along = (r * r + d * d - old[meet] ** 2) / (2 * d)
    foot = z + along[:, None] * direction
    side = np.sqrt(np.maximum(0, r * r - along**2))[:, None] * direction[:, ::-1] * [-1, 1]
    choices = np.vstack([nearest, foot + side, foot - side])
    excess = np.linalg.norm(choices[:, None] - centers, axis=2) - radii
    feasible = choices[(excess <= tol).all(axis=1)]
    if not len(feasible):
        return None
    return feasible[np.argmin(np.linalg.norm(feasible, axis=1))]


class _History:
    def __init__(self, q, law, rtol, panels, sample_count=None):
        self.q = q.copy()
        self.h = q.shape[1] // 2
        self.keep = np.r_[0, 2 : q.shape[1] + 1]
        self.rtol = rtol
        self.step = tau / max(panels, 16 * self.h)
        self.slides = None  # Optional (entry frame, dense ODE solution) on the accepted cycle.
        self.samples = (
            None if sample_count is None else np.arange(sample_count) * tau / sample_count
        )
        self.q[0, 0] += law.preload
        critical = np.r_[0, _stationary(_spectrum(self.q[0]))]
        normal = self.grid(critical) @ self.q[0]
        if normal.min() <= 128 * _EPS * np.sum(abs(self.q[0])):
            raise ReferenceError("Require strictly positive normal force throughout the cycle")
        # The first row now represents R(θ) rather than N(θ).
        self.q[0] *= law.mu
        self.scale = np.max(np.sum(abs(self.q), axis=1))
        self.guard = 256 * _EPS * self.scale
        self.orders = np.arange(1, self.h + 1)
        self.coeff = self.q[:, 1::2] - 1j * self.q[:, 2::2]
        self.rate = 1j * self.orders * self.coeff
        self.spectrum = _spectrum(self.q)
        r, x, y = self.spectrum
        self.base = np.convolve(x, x) + np.convolve(y, y) - np.convolve(r, r)

    def grid(self, t):
        return basis(t, self.h + 1)[..., self.keep]

    def sample_arc(self, start, stop):
        """可选诊断 / Sample the continuous trajectory on a prescribed periodic grid."""
        return self.samples[(self.samples >= start) & (self.samples < stop)]

    def values(self, t):
        return self.q[:, 0] + (self.coeff @ np.exp(1j * t * self.orders)).real

    def cuts(self, c, start=0.0):
        """Stationary cuts of |E+c|²−R², degree at most 2H."""
        series = self.base.copy()
        series[self.h : 3 * self.h + 1] += 2 * c @ self.spectrum[1:]
        phase = _stationary(series)
        t = np.r_[start, phase[(phase > start) & (phase < tau)], tau]
        path = self.grid(t) @ self.q.T
        excess = np.linalg.norm(path[:, 1:] + c, axis=1) - path[:, 0]
        return t, path, excess

    def polish(self, c, t, excess):
        """径向缺口很小时横向仍可能有误差。Enforce static KKT and stationarity in θ."""
        if np.linalg.norm(c) <= self.guard:
            return c
        active = t[excess >= -16 * self.guard]
        path = self.grid(active) @ self.q.T
        normals = (path[:, 1:] + c) / path[:, :1]
        factors, _ = nnls(normals.T, -c)
        keep = factors > self.guard
        if not np.any(keep):
            raise ReferenceError("Degenerate full-stick constraints")

        def kkt(state):
            shift = state[:2]
            angle, load = np.split(state[2:], 2)
            path = self.grid(angle) @ self.q.T
            rates = basis(angle, self.h + 1, 1)[:, self.keep] @ self.q.T
            shear = path[:, 1:] + shift
            unit = shear / path[:, :1]
            return np.r_[
                shift + load @ unit,
                np.linalg.norm(shear, axis=1) - path[:, 0],
                np.sum(unit * rates[:, 1:], axis=1) - rates[:, 0],
            ]

        y0 = np.r_[c, active[keep], factors[keep]]
        result = root(kkt, y0, tol=1e-12)
        if (
            np.max(abs(result.fun)) > 16 * self.guard
            or np.min(result.x[-keep.sum() :]) < -self.guard
            or self.cuts(result.x[:2])[2].max() > 16 * self.guard
        ):
            raise ReferenceError("Unresolved minimum-norm stick offset")
        return result.x[:2]

    def stick(self):
        """Find the minimum-norm static offset by adding violated phases."""
        c = np.zeros(2)
        disks = []
        for _ in range(48):
            t, path, excess = self.cuts(c)
            i = np.argmax(excess)
            if excess[i] <= self.guard:
                return self.polish(c, t, excess)
            disks.append(path[i])
            r, x, y = np.array(disks).T
            c = _nearest(-np.column_stack([x, y]), r, self.guard)
            if c is None:
                return None
        raise ReferenceError("Unresolved full-stick offset")

    def entry(self, start, c):
        """First outward crossing after a release, even within a short slip window."""
        t, _, excess = self.cuts(c, start)
        positive = np.flatnonzero(excess > self.guard)
        if not len(positive):
            return tau
        j = positive[0]
        interior = np.flatnonzero(excess[:j] < -self.guard)
        if not len(interior):
            return start

        def gap(theta):
            r, x, y = self.values(theta)
            return np.hypot(x + c[0], y + c[1]) - r

        return brentq(gap, t[interior[-1]], t[j], xtol=5e-15)

    def slide(self, start, c, moment):
        # 积分相对转角，单向滑移时避免 sin(π) 的舍入误差。
        # Local axes at entry make unidirectional sliding exactly radial.
        initial = self.values(start)[1:] + c
        ux, uy = initial / np.linalg.norm(initial)
        frame = np.array([[ux, -uy], [uy, ux]])
        local = self.rate.copy()
        local[1:] = frame.T @ local[1:]

        def rates(t, state):
            """φ′ = u⊥·E′ / R. 滑移时 λ = u·E′ − R′ > 0。"""
            z = np.exp(1j * t * self.orders)
            r = self.q[0, 0] + (self.coeff[0] @ z).real
            dr, x, y = (local @ z).real
            a, b = cos(state[0]), sin(state[0])
            return (a * y - b * x) / r, (a * x + b * y - dr) / r

        def release(t, state):
            return rates(t, state)[1]

        release.direction = -1
        release.terminal = True
        result = solve_ivp(
            rates,
            (start, tau),
            [0.0, 0.0],
            method="DOP853",
            events=release,
            rtol=self.rtol,
            atol=0.05 * self.rtol,
            max_step=self.step,
            dense_output=moment is not None,
        )
        end = result.t[-1]
        phi, loss = result.y[:, -1]
        if not result.success or end <= start + 16 * _EPS or loss < -self.rtol:
            raise ReferenceError("Unresolved sliding arc")
        if moment is not None:
            if self.slides is not None:
                self.slides.append((frame, result))
            # Integrate on the adaptive ODE panels, independently of the sampled time grid.
            half = np.diff(result.t)[:, None] / 2
            t = (result.t[:-1, None] + half * (1 + _NODES)).ravel()
            a = result.sol(t)[0]
            dr, dx, dy = self.q @ basis(t, self.h + 1, 1)[:, self.keep].T
            ux, uy = frame @ np.array([np.cos(a), np.sin(a)])
            if np.min(dx * ux + dy * uy - dr) < -64 * self.h * self.rtol * self.scale:
                raise ReferenceError("Missed release inside a sliding arc, refine panels")
            quadrature = (half * _WEIGHTS).ravel()
            if self.samples is not None:
                t = self.sample_arc(start, end)
                quadrature = tau / len(self.samples)
            if len(t):
                if self.samples is not None:
                    a = result.sol(t)[0]
                grid = self.grid(t)
                weight = quadrature * (grid @ self.q[0])
                moment += (
                    (frame @ np.array([np.cos(a), np.sin(a)]) * weight)
                    @ grid
                    * weights(self.h + 1)[self.keep]
                )

        r, x, y = self.values(end)
        c = r * (frame @ [cos(phi), sin(phi)]) - [x, y]
        # 只用于初值射击。Tangential memory decays by exp(−∫λ/R) during slip.
        change = exp(-loss) * np.outer(frame @ [-sin(phi), cos(phi)], frame[:, 1])
        return end, c, change

    def cycle(self, initial, integrate=False):
        """Advance the continuous history, optionally accumulating force moments."""
        c = initial.copy()
        jac = np.eye(2)
        r, x, y = self.values(0.0)
        trial = c + [x, y]
        length = np.linalg.norm(trial)
        if length > r:
            u = trial / length
            c = r * u - [x, y]
            jac = (r / length) * (np.eye(2) - np.outer(u, u))
        moment = np.zeros_like(self.q[1:]) if integrate else None
        t = 0.0
        for _ in range(16 * (self.h + 1)):
            stop = self.entry(t, c)
            if integrate and stop > t:
                stick = self.q[1:].copy()
                stick[:, 0] += c
                if self.samples is None:
                    panel = interval_matrix(self.h + 1, t, stop)[np.ix_(self.keep, self.keep)]
                else:
                    grid = self.grid(self.sample_arc(t, stop))
                    w = weights(self.h + 1)[self.keep] * (tau / len(self.samples))
                    panel = w[:, None] * (grid.T @ grid)
                moment += stick @ panel.T
            if stop == tau:
                return c, jac, moment
            t, c, change = self.slide(stop, c, moment)
            jac = change @ jac
            if t == tau:
                return c, jac, moment
        raise ReferenceError("Too many continuous slip events")

    def solve(self):
        c = self.stick()
        if c is not None:
            force = self.q[1:].copy()
            force[:, 0] += c
            return force, False, 0.0
        # Once slip is unavoidable, the constant elastic bias is arbitrary.
        c = -self.q[1:, 0]
        end, jac, _ = self.cycle(c)
        tol = self.rtol * np.sum(abs(self.q[0]))
        for _ in range(24):
            gap = end - c
            matrix = np.eye(2) - jac
            if np.linalg.svd(matrix, compute_uv=False)[-1] < 1e-10:
                raise ReferenceError("Nearly singular periodic shooting map")
            step = np.linalg.solve(matrix, gap)
            if np.max(abs(step)) <= tol and np.max(abs(gap)) <= tol:
                closed, _, force = self.cycle(c, True)
                defect = np.max(abs(closed - c))
                if defect <= tol:
                    return force, True, defect
                break
            # Near the onset of slip, the two-dimensional Newton step can be much too long.
            for k in range(16):
                alpha = 0.5**k
                trial = c + alpha * step
                after, derivative, _ = self.cycle(trial)
                if np.linalg.norm(after - trial) < (1 - 0.1 * alpha) * np.linalg.norm(gap):
                    c, end, jac = trial, after, derivative
                    break
            else:
                c = end
                end, jac, _ = self.cycle(c)
        raise ReferenceError("Continuous friction history did not close")


def reference(q, law, *, rtol=1e-10, panels=64, sample_count=None):
    """Full-contact continuous reference for (points, 3, 1+2H) force coefficients.

    Return incremental force, open fraction (zero), slip and closure gap as in
    jenkins.project. Points are solved independently. law.samples and law.method
    are ignored. panels bounds the maximum ODE step in phase by 2π/panels.
    Optional sample_count replaces only the final force integral by the
    uniform-grid projection of the continuous solution, to measure aliasing.
    """
    if not np.isrealobj(q):
        raise ValueError("Expected real coefficient pairs")
    q = np.asarray(q, dtype=float)
    if q.ndim != 3 or q.shape[1] != 3 or q.shape[2] % 2 != 1 or not np.isfinite(q).all():
        raise ValueError("Expected finite (points, 3, 1+2H) force coefficients")
    if not 1e-13 <= rtol <= 1e-4 or type(panels) is not int or panels < 4:
        raise ValueError("Use 1e-13 <= rtol <= 1e-4 and at least four panels")
    if sample_count is not None and (type(sample_count) is not int or sample_count < q.shape[2]):
        raise ValueError("Expected at least 1+2H samples for diagnostic projection")
    force = q.copy()
    slip = np.zeros(len(q), bool)
    defect = np.zeros(len(q))
    for i, point in enumerate(q):
        try:
            history = _History(point, law, rtol, panels, sample_count)
            if law.mu == 0:
                force[i, 1:] = 0
            else:
                force[i, 1:], slip[i], defect[i] = history.solve()
        except ReferenceError as error:
            raise ReferenceError(f"Point {i}: {error}") from error
    return force, np.zeros(len(q)), slip, defect
