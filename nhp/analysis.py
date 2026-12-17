"""沿已收敛分支做稳定性与灵敏度分析 / Postprocess accepted HB states."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import isfinite

import numpy as np

from .sensitivity import SensitivitySolver
from .stability import StabilitySolver


def _indices(curve, indices):
    """按给定顺序选点，保留折返 / Select by step, never by sorted frequency."""
    steps = np.arange(len(curve.values))
    if indices is not None:
        key = indices if isinstance(indices, slice) else np.asarray(indices)
        steps = np.atleast_1d(steps[key])
    if steps.ndim != 1 or not steps.size:
        raise ValueError("select at least one point with a one-dimensional index")
    return steps


def _states(problem, curve, indices):
    """扫参时逐点恢复力律参数 / Keep the reference problem unchanged."""
    for i in indices:
        value = float(curve.values[i])
        if curve.coordinate == "w":
            current, w = problem, value
        else:
            current = problem.with_parameters(**{curve.coordinate: value})
            w = curve.frequency
        if w is None or not isfinite(w) or w <= 0:
            raise ValueError("analysis requires a positive finite frequency")
        yield current, current.scalar(w), current.coefficients(curve.coefficients[i])


@dataclass(frozen=True)
class StabilityResult:
    indices: np.ndarray
    growth: np.ndarray
    status: np.ndarray


@dataclass(frozen=True)
class Stability:
    """Hill 增长率 σ = max Re(λ)。|σ| ≤ tolerance 表示临界，需加阶复核。

    Store one growth rate per point. Request individual modes with StabilitySolver.
    """

    tolerance: float = 1e-7

    def __post_init__(self):
        if not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")

    def solve(self, problem, curve, *, indices=None):
        """可选步号或切片 / Analyse all accepted steps or a selection."""
        steps = _indices(curve, indices)
        growth = np.empty(len(steps))
        for row, (current, w, q) in enumerate(_states(problem, curve, steps)):
            exponents, _ = StabilitySolver(current).solve(w, q)
            growth[row] = exponents[:, 0].max()
        if not np.isfinite(growth).all():
            raise ValueError("non-finite Hill growth rate")
        status = np.full(len(steps), "marginal")
        status[growth < -self.tolerance] = "stable"
        status[growth > self.tolerance] = "unstable"
        return StabilityResult(steps, growth, status)


@dataclass(frozen=True)
class SensitivityResult:
    """每个数组与所选 Fourier 系数同形 / Shape (points, 1, 2 Nh Nf)."""

    indices: np.ndarray
    gradient: dict[str, np.ndarray]
    hessian: dict[tuple[str, str], np.ndarray] | None


@dataclass(frozen=True)
class Sensitivity:
    """正则点的 Fourier 系数灵敏度 / Implicit derivatives at regular points.

    J q_p = -R_p. 参数为 'w' 或标量力律参数。Exact folds require a different
    parametrization. Mixed partials assume a smooth local contact sequence.
    """

    parameters: tuple[str, ...] = ("w",)
    second_order: bool = False

    def __post_init__(self):
        names = (self.parameters,) if isinstance(self.parameters, str) else tuple(self.parameters)
        if not names or any(not isinstance(p, str) or not p for p in names):
            raise ValueError("provide at least one nonempty parameter name")
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique")
        object.__setattr__(self, "parameters", names)

    def solve(self, problem, curve, *, indices=None):
        """按名取导数 / Use gradient['k'] or hessian['k', 'w']."""
        for p in self.parameters:
            if p != "w":
                problem.validate_parameter(p)
        steps = _indices(curve, indices)
        shape = (len(steps), *curve.coefficients.shape[1:])
        gradient = {p: np.empty(shape) for p in self.parameters}
        hessian = None
        if self.second_order:
            pairs = list(combinations_with_replacement(self.parameters, 2))
            hessian = {}
            for p, r in pairs:
                hessian[p, r] = hessian[r, p] = np.empty(shape)

        for row, (current, w, q) in enumerate(_states(problem, curve, steps)):
            solver = SensitivitySolver(current)
            if hessian is None:
                for p in self.parameters:
                    gradient[p][row] = solver.solve1(w, q, p).detach().cpu().numpy()
            else:
                # solve2 已返回一阶量 / Reuse q_p and compute each q_pr only once.
                for p, r in pairs:
                    first, second = solver.solve2(w, q, (p, r))
                    if p == r:
                        gradient[p][row] = first.detach().cpu().numpy()
                    hessian[p, r][row] = second.detach().cpu().numpy()
        return SensitivityResult(steps, gradient, hessian)
