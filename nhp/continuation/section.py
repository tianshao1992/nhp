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
    """Re-solve normal to the chord. Require both equation and event residuals ≤ tol."""
    if not 0 < tol < np.inf:
        raise ValueError("Expected a positive finite section tolerance")
    chord = right.state - left.state
    if min(chord @ left.tangent, chord @ right.tangent) <= 0:
        raise ArithmeticError("Refine the branch before locating a section")
    points = {0.0: left, 1.0: right}

    def value(s):
        if s not in points:
            # Relaxing an event tolerance must not also loosen the HB correction.
            points[s] = correct_section(
                linearize, left.state + s * chord, chord, tol=min(tol, 1e-10)
            )
        result = event(points[s])
        if not np.isfinite(result):
            raise ArithmeticError("Nonfinite event value")
        return result

    s = brentq(value, 0, 1, xtol=min(1e-11, tol))
    # A jump in a switching tangent can change sign without passing through zero.
    if abs(value(s)) > tol:
        raise ArithmeticError("Unresolved event residual after section search")
    return points[s]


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


def first_return(linearize, start, left, right, *, radius, tol=1e-7):
    """Detect a forward return to the initial normal plane in scaled coordinates.

    Only accept a re-solved intersection near the original *state* with
    consistent orientation. Call on consecutive steps after leaving the seed.
    """
    if not 0 < tol < radius < np.inf:
        raise ValueError("Need 0 < closure tolerance < search radius")
    normal = start.tangent
    distance = (right.state - start.state) @ normal
    if (
        not (left.state - start.state) @ normal < 0 <= distance
        or np.linalg.norm(right.state - start.state) > radius
        or right.tangent @ normal < 0.8
    ):
        return None
    hit = correct_section(linearize, right.state - distance * normal, normal)
    if np.linalg.norm(hit.state - start.state) <= tol and hit.tangent @ normal > 0.99:
        return hit
    return None


def split_sections(linearize, path, monitor, *, tol=1e-10):
    """在状态切换处分段。Insert signed crossings before looking for paired folds.

    The monitor may return one signed margin per joint. Resolve at most one
    crossing per margin per step. Tangencies without a sign change still
    require local refinement. The original points and orientation are kept.
    """
    if not 0 < tol < np.inf:
        raise ValueError("Expected a positive finite section tolerance")
    result = []
    a = None
    for right in path:
        b = np.atleast_1d(monitor(right))
        if b.ndim != 1 or not np.isfinite(b).all():
            raise ArithmeticError("Expected finite switching margins")
        if a is not None:
            left = result[-1]
            if a.shape != b.shape:
                raise ValueError("Switching margins changed size")
            cuts = []
            for i in np.flatnonzero(((a < 0) & (b > 0)) | ((a > 0) & (b < 0))):

                def event(p, i=i):
                    return np.atleast_1d(monitor(p))[i]

                cuts.append(locate_section(linearize, left, right, event, tol=tol))
            for point in sorted(cuts, key=lambda p: left.tangent @ (p.state - left.state)):
                if min(np.linalg.norm(point.state - v.state) for v in (result[-1], right)) > tol:
                    result.append(point)
        result.append(right)
        a = b
    return result


def section_events(linearize, path, events, *, tol=1e-10):
    """Find signed events in branch order, allowing one simple parameter fold per step.

    Scale event values and the residual to the same absolute tolerance.
    More than one turn within a step can still be missed.
    """
    if not 0 < tol < np.inf:
        raise ValueError("Expected a positive finite section tolerance")
    for i, (left, right) in enumerate(zip(path, path[1:])):
        nodes = (left, right)
        if left.tangent[-1] * right.tangent[-1] < 0:
            # 两侧分别找交点 / Equal endpoint signs can hide two target crossings.
            turn = locate_section(linearize, left, right, lambda p: p.tangent[-1], tol=tol)
            nodes = (left, turn, right)
        found = []
        for label, event in events.items():
            values = [event(p) for p in nodes]
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite event value")
            if len(nodes) == 3 and abs(values[1]) <= tol:
                values[1] = 0.0  # One shared event at the corrected turning point.
            if i == 0 and values[0] == 0:
                yield label, left
            for j, (a, b) in enumerate(zip(values, values[1:])):
                if b == 0:
                    found.append((label, nodes[j + 1]))
                elif a < 0 < b or b < 0 < a:
                    p = locate_section(linearize, nodes[j], nodes[j + 1], event, tol=tol)
                    found.append((label, p))
        yield from sorted(found, key=lambda item: left.tangent @ (item[1].state - left.state))
