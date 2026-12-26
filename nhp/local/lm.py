"""Levenberg–Marquardt 局部校正 / Dense LM using a supplied Jacobian."""

from numbers import Integral

import numpy as np
from scipy.optimize import least_squares

from ..timing import timed
from .newton import SolveInfo, SolverError, _Solver


def _rounded_newton(x, f, jac):
    """Compensate the rounded Newton update using columns of the same tangent."""
    trial = x + np.linalg.solve(jac, -f)
    # The computed increment may disappear when added to a large coefficient.
    # 只用舍入后的实际增量估计缺陷。逐次选择使线性化残差平方降幅最大的单列。
    defect = f + jac @ (trial - x)
    square = np.sum(jac * jac, axis=0)
    if not np.all((square > 0) & np.isfinite(square)):
        return trial
    for _ in range(min(len(x), 12)):
        dot = defect @ jac
        candidate = trial - dot / square
        step = candidate - trial
        change = step * (2 * dot + step * square)
        j = change.argmin()
        if not change[j] < 0:
            break
        trial[j] = candidate[j]
        defect += step[j] * jac[:, j]
    return trial


def _correct(residual, jacobian, initial, max_err, max_nfev, scale, polish=False):
    if not isinstance(max_nfev, Integral) or isinstance(max_nfev, bool) or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    if not 0 < max_err < np.inf:
        raise ValueError("require a finite positive tolerance")
    result = least_squares(
        residual,
        np.asarray(initial, dtype=float).ravel(),
        jac=jacobian,
        method="lm",
        max_nfev=max_nfev,
    )
    # 驻点可以有非零残差。Check equilibrium even after a successful LM exit.
    x, f, calls = result.x, result.fun, result.nfev
    error = float(np.linalg.norm(f, np.inf))
    if polish and result.status in (3, 4) and f.size == x.size:
        # Only retry a small-step exit. Re-evaluate the true nonlinear residual.
        for _ in range(min(4, max_nfev - calls)):
            if error / scale <= max_err:
                break
            try:
                trial = _rounded_newton(x, f, jacobian(x))
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(trial).all() or np.array_equal(trial, x):
                break
            if np.linalg.norm(trial - x, np.inf) > 1e-6 * max(1.0, np.linalg.norm(x, np.inf)):
                break
            value = residual(trial)
            calls += 1
            norm = float(np.linalg.norm(value, np.inf))
            if not norm < error:
                break
            x, f, error = trial, value, norm
    ok = error / scale <= max_err and np.isfinite(x).all()
    message = "converged" if ok else f"LM residual {error / scale:.3g} exceeds {max_err:.3g}"
    info = SolveInfo(bool(ok), calls, error, error / scale, 0.0, None, 1, message)
    return x, info


def solve_lm(residual, jacobian, initial, *, max_err=1e-8, max_nfev=150, polish=False):
    """求解 NumPy 方程 / Accept only ‖R(x)‖∞ ≤ max_err (absolute units).

    The residual can have more equations than unknowns. A stationary least-squares
    point that fails the residual test raises SolverError.
    For square equations, polish retries a rejected small-step exit with up to
    four local corrections inside the remaining residual-evaluation budget.
    """
    x, info = _correct(residual, jacobian, initial, max_err, max_nfev, 1.0, polish)
    if not info.converged:
        raise SolverError(info)
    return x


class LMSolver(_Solver):
    """定频 LM / Solve ‖R(q,ω)‖∞ ≤ max_err·max(1, ‖F‖∞) as in NewtonSolver.

    SciPy counts residual evaluations (nfev) for max_iter and last_info.iterations.
    The dense LM step runs on the CPU. HB assembly uses the configured backend.
    """

    def __init__(self, problem, max_iter=150, max_err=1e-8):
        super().__init__(problem, max_iter, max_err)

    def _system(self, w):
        p = self.balance
        w = p.scalar(w)
        if not 0 < w.item() < np.inf:
            raise ValueError("frequency must be positive and finite")
        matrix, forcing = p.matrix(w), p.forcing(w)

        def evaluate(x, jacobian):
            return p.equilibrium(p.coefficients(x), w, jacobian, matrix=matrix, forcing=forcing)

        def residual(x):
            return evaluate(x, False)[0][0].cpu().numpy()

        def jacobian(x):
            return evaluate(x, True)[1][0].cpu().numpy()

        return residual, jacobian, matrix, forcing

    def equations(self, w):
        """定频残差与切线 / NumPy functions for discovery in full HB coordinates."""
        residual, jacobian, _, _ = self._system(w)
        return residual, jacobian

    @timed("solver.lm")
    def solve_w_X(self, w, X0=None):
        """校正整组 Fourier 系数 / Correct one harmonic-balance initial guess."""
        p = self.balance
        residual, jacobian, matrix, forcing = self._system(w)
        q = self._linear_seed(matrix, forcing) if X0 is None else p.coefficients(X0)
        x, self.last_info = _correct(
            residual,
            jacobian,
            q.cpu().numpy(),
            self.max_err,
            self.max_iter,
            self._force_scale(forcing),
        )
        if not self.last_info.converged:
            raise SolverError(self.last_info)
        return p.coefficients(x)
