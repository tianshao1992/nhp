"""实参数同伦 / Warm-start a target problem from an easier family of equilibria."""

from math import isfinite
from numbers import Integral

from ..local import NewtonSolver, SolverError


def homotopy(
    family,
    omega,
    *,
    initial=None,
    steps=8,
    min_step=1e-5,
    solver=NewtonSolver,
    max_iter=40,
    max_err=1e-10,
):
    """逐步求 R(q, ω; t) = 0 / Yield (t, q, info) from t=0 through t=1.

    family(t) builds an HB problem with the same physical coordinates and harmonic
    layout. A failed correction retries from the last accepted state at half step.
    This follows a regular real path. Use arclength continuation near a fold.
    """
    if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not 0 < min_step <= 1 / steps or not isfinite(omega) or omega <= 0:
        raise ValueError("require 0 < min_step <= 1/steps and positive finite frequency")

    def correct(problem, seed):
        local = solver(problem, max_iter=max_iter, max_err=max_err)
        q = local.solve_w_X(omega, X0=seed)
        return q, local.last_info

    start = family(0.0)
    q, info = correct(start, initial)
    yield 0.0, q, info

    t, step = 0.0, 1 / steps
    while t < 1:
        target = min(1.0, t + step)
        if 1 - target < 1e-14:
            target = 1.0
        problem = family(target)
        if (problem.Nf, problem.Nh) != (start.Nf, start.Nh):
            raise ValueError("the DOFs and harmonic order must stay fixed along a homotopy")
        try:
            q, info = correct(problem, q)
        except SolverError:
            # 只回退数值校正失败的步 / Invalid model definitions propagate.
            step = (target - t) / 2
            if step < min_step or t + step == t:
                raise
            continue
        t = target
        yield t, q, info
        step = min(1 / steps, 2 * step)
