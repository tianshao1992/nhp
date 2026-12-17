"""单个立方弹簧的多解搜索 / First-harmonic seeds for one cubic spring."""

from math import isfinite

import numpy as np
from scipy.optimize import brentq

from .forces import CoupledCubic, Cubic
from .harmonic import DynamicStiffness
from .solver import NewtonSolver
from .sweep import _same_state


class CubicSearch:
    """凝聚到一维伸长量 / Condense a grounded or relative spring to one coordinate.

    For X = a₁ - i b₁, r = bᵀX, solve D[u, v] = [F, b] at the requested ω.
    Then r(1 + G|r|²) = d, G = 3k bᵀv/4, d = bᵀu. Only zero-mean H=1
    solutions are enumerated. Higher orders receive zero-padded initial guesses.
    """

    def __init__(self, problem):
        force = problem.fn
        if type(problem.linear) is not DynamicStiffness:
            raise ValueError("cubic search assumes constant physical M, C, K")
        if problem.Nh < 2 or problem.config.samples <= 4 * (problem.Nh - 1):
            raise ValueError("cubic search requires H >= 1 and samples > 4H")
        dofs = np.asarray(force.DOF).reshape(-1)
        self.b = np.zeros(problem.Nf)
        if type(force) is Cubic and len(dofs) == 1:
            self.b[dofs] = 1
        elif type(force) is CoupledCubic and len(dofs) == 2:
            self.b[dofs] = (-1, 1)
        else:
            raise ValueError("require one Cubic or CoupledCubic spring")
        model = problem.model
        self.K, self.C, self.M = (a.detach().cpu().numpy() for a in (model.K, model.C, model.M))
        self.problem = problem

    def _reduce(self, w):
        w = float(w)
        if not isfinite(w) or w <= 0:
            raise ValueError("frequency must be positive and finite")
        p = self.problem
        force = p.forcing(p.scalar(w)).cpu().numpy().reshape(-1, p.Nf)
        if force[:2].any() or force[4:].any():
            raise ValueError("require a first-harmonic load without DC")
        k = self.problem.fn.k
        k = np.asarray(k.detach().cpu() if hasattr(k, "detach") else k)
        if k.size != 1 or not np.isfinite(k).all() or k.item() == 0:
            raise ValueError("require a nonzero scalar cubic stiffness")
        a = 0.75 * k.item()
        D = self.K - w**2 * self.M + 1j * w * self.C
        rhs = np.column_stack((force[2] - 1j * force[3], self.b))
        u, v = np.linalg.solve(D, rhs).T
        return self.b @ u, a * (self.b @ v), u, a * v

    def seeds(self, w):
        """返回按弹簧幅值排序的初值 / Enumerate distinct roots at one regular frequency."""
        d, g, u, v = self._reduce(w)
        result = []
        for s in _squared_amplitudes(d, g):
            r = d / (1 + g * s)
            X = u - s * r * v
            q = np.zeros((2 * self.problem.Nh, self.problem.Nf))
            q[2], q[3] = X.real, -X.imag
            result.append(self.problem.coefficients(q))
        return result

    def roots(self, w, *, max_err=1e-11, rtol=1e-7):
        """在目标阶数校正并去重 / Correct at the requested H. H>1 can have extra roots."""
        if not 0 < rtol < 1:
            raise ValueError("require 0 < rtol < 1")
        solver = NewtonSolver(self.problem, max_iter=40, max_err=max_err)
        roots = []
        for seed in self.seeds(w):
            q = solver.solve_w_X(w, X0=seed)
            if not any(_same_state(q, other, rtol) for other in roots):
                roots.append(q)
        return roots

    def uncovered(self, w, curves, *, rtol=1e-7):
        """找出已追踪支未通过的解 / Compare corrected roots with branch crossings."""
        known = [q for curve in curves for q in curve.crossings(self.problem, w, rtol=rtol)]
        return [
            q for q in self.roots(w, rtol=rtol) if not any(_same_state(q, x, rtol) for x in known)
        ]

    def folds(self, frequencies):
        """细化判别式变号点 / Bracket H=1 folds on a user grid (rad/s).

        Two folds in one cell and tangencies can be missed. Refine and compare.
        """

        def discriminant(w):
            d, g, _, _ = self._reduce(w)
            if g == 0:
                return -4.0
            z, t = g.real / abs(g), abs(g) * abs(d) ** 2
            return 4 * (z**2 - 1) + (32 * z**3 - 36 * z) * t - 27 * t**2

        grid = np.asarray(frequencies, dtype=float)
        if grid.ndim != 1 or grid.size < 2 or not np.all(np.diff(grid) > 0):
            raise ValueError("supply a strictly increasing frequency grid")
        values = np.array([discriminant(w) for w in grid])
        changes = np.flatnonzero(np.signbit(values[1:]) != np.signbit(values[:-1]))
        return np.unique([brentq(discriminant, grid[i], grid[i + 1]) for i in changes])


def _squared_amplitudes(d, g):
    """s = |r|². Scale to y = |G|s before solving y³ + 2zy² + y − t = 0."""
    if g == 0:
        return [abs(d) ** 2]
    if d == 0 and g.imag == 0 and g.real < 0:
        raise ValueError("the unforced resonant phase is undetermined")
    z, t = g.real / abs(g), abs(g) * abs(d) ** 2

    def polynomial(y):
        return y * ((y + z) ** 2 + (g.imag / abs(g)) ** 2) - t

    # 在每个单调区间上找根，折点只计一次 / Split at stationary points.
    bounds = [0.0, 2 + np.cbrt(t)]
    if z < -np.sqrt(3) / 2:
        delta = np.sqrt(4 * z**2 - 3)
        bounds[1:1] = [(-2 * z - delta) / 3, (-2 * z + delta) / 3]
    values = [polynomial(y) for y in bounds]
    roots = []
    for i, value in enumerate(values):
        if abs(value) <= 64 * np.finfo(float).eps * t:
            values[i] = 0.0
            roots.append(bounds[i])
        elif i and values[i - 1] != 0 and (value < 0) != (values[i - 1] < 0):
            roots.append(brentq(polynomial, bounds[i - 1], bounds[i], xtol=np.finfo(float).tiny))
    return np.asarray(roots) / abs(g)
