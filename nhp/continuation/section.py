"""矩阵自由的伪弧长校正 / Real, scaled coordinates with a scalar parameter last."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, gmres


def bordered(jac, column, row, rhs, *, corner=0.0):
    """Solve [J b; aᵀ c] x = rhs without inverting J at a fold."""
    n = row.size
    if jac.shape != (n, n) or column.shape != (n,) or row.shape != (n,) or rhs.shape != (n + 1,):
        raise ValueError("Inconsistent dimensions for the bordered system")

    def product(x):
        return np.r_[jac @ x[:-1] + column * x[-1], row @ x[:-1] + corner * x[-1]]

    op = LinearOperator((n + 1,) * 2, matvec=product, dtype=float)
    x, info = gmres(op, rhs, rtol=1e-9, atol=1e-14, restart=50, maxiter=5)
    if (
        info
        or not np.isfinite(x).all()
        or np.linalg.norm(op @ x - rhs) > 2e-9 * np.linalg.norm(rhs) + 2e-14
    ):
        raise ArithmeticError("Unresolved bordered solve")
    return x


@dataclass
class Section:
    """An accepted intersection and its unit tangent, oriented along the section normal."""

    state: np.ndarray
    tangent: np.ndarray
    residual: float
    steps: int


def correct_section(linearize, predictor, normal, *, tol=1e-10, limit=10):
    """校正到切面 nᵀ(z−z₀)=0。linearize(z) returns R, ∂R/∂q and ∂R/∂p.

    Use dimensionless or explicitly scaled z = [q, p]. R and the parameter
    column are flat, and the Jacobian may be a real LinearOperator.
    """
    z, normal = map(np.asarray, (predictor, normal))
    if (
        z.ndim != 1
        or z.size < 2
        or z.shape != normal.shape
        or not all(np.isrealobj(v) and np.isfinite(v).all() for v in (z, normal))
        or not 0 < np.linalg.norm(normal) < np.inf
        or not 0 < tol < np.inf
        or type(limit) is not int
        or limit < 0
    ):
        raise ValueError("Expected a finite state, nonzero normal and valid Newton controls")
    origin = z.astype(float, copy=True)
    n = normal / np.linalg.norm(normal)
    z = origin.copy()
    for step in range(limit + 1):
        r, jac, column = linearize(z)
        if np.shape(r) != (z.size - 1,) or not np.isrealobj(r) or not np.isrealobj(column):
            raise ValueError("Expected a real flat residual and parameter column")
        rhs = np.r_[r, n @ (z - origin)]
        if not np.isfinite(rhs).all():
            raise ArithmeticError("Nonfinite section residual")
        error = float(np.max(abs(rhs)))
        if error <= tol:
            rhs.fill(0)
            rhs[-1] = 1
            t = bordered(jac, column, n[:-1], rhs, corner=n[-1])
            return Section(z, t / np.linalg.norm(t), error, step)
        if step == limit:
            break
        z -= bordered(jac, column, n[:-1], rhs, corner=n[-1])
    raise ArithmeticError(f"Section did not converge, residual {error:g}")


def locate_section(linearize, left, right, event, *, tol=1e-10):
    """Re-solve on planes normal to the chord. Never interpolate physical results."""
    chord = right.state - left.state
    if min(chord @ left.tangent, chord @ right.tangent) <= 0:
        raise ArithmeticError("Refine the branch before locating a section")
    points = {0.0: left, 1.0: right}

    def value(s):
        if s not in points:
            points[s] = correct_section(linearize, left.state + s * chord, chord, tol=tol)
        return event(points[s])

    return points[brentq(value, 0, 1, xtol=1e-11)]


def trace_sections(
    linearize, first, done, *, step=0.08, limit=800, retry_errors=(ArithmeticError,)
):
    """Follow one branch in order, reducing steps after failures or sharp turns."""
    if not 0 < step < np.inf or type(limit) is not int or limit < 1:
        raise ValueError("Need a positive step and point budget")
    point = first
    yield point
    if done(point):
        return
    for _ in range(limit):
        for retry in range(9):
            ds = step / 2**retry
            seed = point.state + ds * point.tangent
            try:
                trial = correct_section(linearize, seed, point.tangent)
                if (
                    np.linalg.norm(trial.state - seed) > ds / 2
                    or trial.tangent @ point.tangent < 0.8
                ):
                    raise ArithmeticError("Refine around a sharp turn")
                break
            except retry_errors:
                if retry == 8:
                    raise
        yield trial
        if done(trial):
            return
        point = trial
    raise ArithmeticError("Point budget exhausted before the target section")


def section_events(linearize, path, events):
    """Yield (label, section) for sign changes, counting a shared endpoint once."""
    for i, (left, right) in enumerate(zip(path, path[1:])):
        found = []
        for label, event in events.items():
            a, b = event(left), event(right)
            if not np.isfinite([a, b]).all():
                raise ArithmeticError("Nonfinite event value")
            if i == 0 and a == 0:
                yield label, left
            if a < 0 < b or b < 0 < a or b == 0:
                found.append((label, locate_section(linearize, left, right, event)))
        yield from sorted(found, key=lambda item: left.tangent @ (item[1].state - left.state))
