"""双切向连续变分 / Differentiate regular, persistently closed Jenkins histories."""

import numpy as np

from .analytic.fourier import basis, interval_matrix, weights
from .jenkins_open import _validated
from .jenkins_open_tangent import open_tangent
from .jenkins_quadrature import collocate, refine
from .jenkins_reference import _NODES, _WEIGHTS, ReferenceError, _History, _spectrum, _stationary
from .jenkins_tangent import TangentError


def _stick_derivative(history, force, mu):
    """Full stick with the least-norm offset, including motion of the active phase."""
    q = history.q
    w = q.shape[1]
    dc = np.zeros((2, 3 * w))
    c = force[:, 0] - q[1:, 0]
    t, y, excess = history.cuts(c)
    tol = 1e-9 * history.scale
    if max(excess) < -tol:
        return dc
    # The two end points of the period represent the same constraint.
    active = np.flatnonzero(abs(excess[:-1]) < tol)
    if len(active) > 1:
        # Roots at the cut can occur again at 2π after rounding or rotation.
        angles = t[active]
        distinct = np.diff(np.r_[angles, angles[0] + 2 * np.pi]) > 1e-10
        active = active[distinct]
    if not len(active) or len(active) > 2 or np.linalg.norm(c) < tol:
        raise TangentError("Degenerate active set in continuous stick")
    t = t[active]
    radius = y[active, 0]
    shear = y[active, 1:] + c
    u = shear / radius[:, None]
    grid = history.grid(t)
    if len(t) == 2:
        if abs(np.linalg.det(u)) < 1e-8 or min(np.linalg.solve(u.T, -c)) < tol:
            raise TangentError("Non-transverse static constraints")
        rhs = np.hstack([mu * grid, -u[:, :1] * grid, -u[:, 1:] * grid])
        return np.linalg.solve(u, rhs)

    # One active constraint at a maximum of |E|−R.  Differentiate its
    # stationarity condition as well as c = R E/|E| − E.
    e = y[active[0], 1:]
    length = np.linalg.norm(e)
    if length < tol:
        raise TangentError("Degenerate active disk")
    direction = e / length
    d1, d2 = [basis(t[0], history.h + 1, j)[history.keep] for j in (1, 2)]
    dr, dx, dy = q @ d1
    tangent = np.array([dx, dy])
    projection = (np.eye(2) - np.outer(direction, direction)) / length
    z = projection @ tangent
    curvature = np.r_[-1, direction] @ (q @ d2) + tangent @ z
    if curvature >= -tol:
        raise TangentError("Degenerate static phase")
    dt = (
        -np.r_[-mu * d1, np.outer(z, grid[0]).ravel() + np.outer(direction, d1).ravel()] / curvature
    )
    dc[:, :w] = np.outer(direction, mu * grid[0])
    jac = radius[0] * projection - np.eye(2)
    dc[:, w:] = np.kron(jac, grid[0])
    return dc + np.outer(dr * direction + jac @ tangent, dt)


def _slide(history, frame, path, dc, mu):
    """η = R δφ. Advance its linear equation on the accepted ODE panels."""
    w = history.q.shape[1]
    start, end = path.t[0], path.t[-1]
    # One extra vector pair transports the unknown initial slider offset.
    size = dc.shape[1]
    b0 = history.grid(start)
    eta = frame[:, 1] @ dc
    eta[w : 3 * w] += np.outer(frame[:, 1], b0).ravel()
    edges = path.t
    for attempt in range(2):
        half = np.diff(edges) / 2
        t = (edges[:-1, None] + half[:, None] * (1 + _NODES)).ravel()
        angle = path.sol(t)[0]
        u = (frame @ np.array([np.cos(angle), np.sin(angle)])).T
        grid = history.grid(t)
        rate = basis(t, history.h + 1, 1)[:, history.keep]
        r = grid @ history.q[0]
        speed = rate @ history.q[1:].T
        damping = ((u * speed).sum(axis=1) - rate @ history.q[0]) / r
        if attempt:
            break
        edges = refine(edges, damping)
        if edges is path.t:
            break
    transverse = u[:, ::-1] * [-1, 1]
    phi_dot = (transverse * speed).sum(axis=1) / r
    rhs = np.zeros((len(t), size))
    rhs[:, :w] = -mu * phi_dot[:, None] * grid
    rhs[:, w : 3 * w] = (transverse[:, :, None] * rate[:, None, :]).reshape(len(t), 2 * w)

    eta_grid, eta = collocate(half, damping, rhs, eta)
    dt = transverse[:, :, None] * eta_grid[:, None, :]
    dt[:, :, :w] += mu * u[:, :, None] * grid[:, None, :]
    projection = (
        (half[:, None] * _WEIGHTS).ravel()[:, None] * grid * weights(history.h + 1)[history.keep]
    )
    moment = projection.T @ dt.transpose(1, 0, 2)

    # At release T′=E′. The release-time terms in δ(T−E) cancel.
    a = path.y[0, -1]
    last = frame @ np.array([np.cos(a), np.sin(a)])
    new = np.outer([-last[1], last[0]], eta)
    b1 = history.grid(end)
    new[:, :w] += mu * np.outer(last, b1)
    new[:, w : 3 * w] -= np.kron(np.eye(2), b1)
    return moment, new


def _jacobian(history, force, mu):
    w = history.q.shape[1]
    tangent = np.eye(3 * w)
    if not history.slides:
        tangent[[w, 2 * w]] += _stick_derivative(history, force, mu)
        return tangent

    size = 3 * w + 2
    dc = np.zeros((2, size))
    dc[:, -2:] = np.eye(2)
    moments = np.zeros((2, w, size))

    def stick(a, b):
        if b <= a:
            return
        panel = interval_matrix(history.h + 1, a, b)[np.ix_(history.keep, history.keep)]
        moments[0, :, w : 2 * w] += panel
        moments[1, :, 2 * w : 3 * w] += panel
        moments[:] += panel[None, :, :1] * dc[:, None, :]

    last = 0.0
    for frame, path in history.slides:
        stick(last, path.t[0])
        moment, dc = _slide(history, frame, path, dc, mu)
        moments += moment
        last = path.t[-1]
    stick(last, 2 * np.pi)
    periodic = np.eye(2) - dc[:, -2:]
    if np.linalg.svd(periodic, compute_uv=False)[-1] < 1e-8:
        raise TangentError("Ill-conditioned continuous history")
    initial = np.linalg.solve(periodic, dc[:, :-2])
    moments = moments.reshape(2 * w, size)
    tangent[w:] = moments[:, :-2] + moments[:, -2:] @ initial
    return tangent


def closed_tangent(q, law, *, rtol=1e-10, panels=64):
    """Return continuous force and dF/dq for strictly positive normal force.

    Force-scaled real inputs (points,3,2H+1). The block convention and
    first four return values match jenkins_tangent.project_and_tangent.
    """
    q = _validated(q, rtol, panels)
    n, _, w = q.shape
    force = q.copy()
    slip = np.zeros(n, bool)
    defect = np.zeros(n)
    blocks = np.zeros((n, 3 * w, 3 * w))
    for i, point in enumerate(q):
        try:
            path = _History(point, law, rtol, panels)
            if law.mu == 0:
                force[i, 1:] = 0
                blocks[i, :w, :w] = np.eye(w)
                continue
            path.slides = []
            force[i, 1:], slip[i], defect[i] = path.solve()
            blocks[i] = _jacobian(path, force[i, 1:], law.mu)
        except (TangentError, ReferenceError) as error:
            raise type(error)(f"Point {i}: {error}") from error
    return force, np.zeros(n), slip, defect, blocks


def continuous_tangent(q, law, *, rtol=1e-10, panels=64):
    """One contact surface may contain closed, separating and detached points."""
    q = _validated(q, rtol, panels)
    n, _, w = q.shape
    normal = q[:, 0].copy()
    normal[:, 0] += law.preload
    closed = normal[:, 0] > np.sum(abs(normal[:, 1:]), axis=1)
    for i in np.flatnonzero(~closed):
        angles = np.r_[0, _stationary(_spectrum(normal[i]))]
        values = basis(angles, w // 2 + 1)[:, np.r_[0, 2 : w + 1]] @ normal[i]
        closed[i] = values.min() > 0
    if closed.all():
        return closed_tangent(q, law, rtol=rtol, panels=panels)
    if not closed.any():
        return open_tangent(q, law, rtol=rtol, panels=panels)
    result = (
        np.empty_like(q),
        np.empty(n),
        np.empty(n, bool),
        np.empty(n),
        np.empty((n, 3 * w, 3 * w)),
    )
    for mask, evaluate in ((closed, closed_tangent), (~closed, open_tangent)):
        batch = evaluate(q[mask], law, rtol=rtol, panels=panels)
        for output, value in zip(result, batch, strict=True):
            output[mask] = value
    return result
