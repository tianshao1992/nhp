"""曲边四面体 / Bound det J on the reference tetrahedron and test a local geometry change."""

from itertools import product

import numpy as np
from scipy.optimize import minimize

from research.sector_mesh.t10 import _jacobian, _mesh, _shape

# det J is cubic. Evaluate it at the 20 barycentric lattice points of degree 3.
_ALPHA = np.array([a for a in product(range(4), repeat=4) if sum(a) == 3])
_POINTS = _ALPHA / 3
_GRAD = _shape(_POINTS)[1]
_B = 6 * np.prod(_POINTS[:, None, :] ** _ALPHA / np.array([1, 1, 2, 6])[_ALPHA], axis=2)
_INVERSE = np.linalg.inv(_B)


def bounds(x, cells):
    """20 Bernstein coefficients per cell, divided by the straight-corner determinant.

    All positive is sufficient for a positive local Jacobian. A negative non-vertex
    coefficient alone is inconclusive. This does not detect global self-intersections.
    """
    x, cells = _mesh(x, cells, 10)
    ref = np.linalg.det(x[cells[:, 1:4]] - x[cells[:, :1]])
    if not np.all(ref > 0):
        raise ValueError("Expected positive straight-corner determinants")
    result = np.empty((len(cells), 20))
    for i in range(0, len(cells), 2048):
        sl = slice(i, i + 2048)
        det = np.linalg.det(_jacobian(x[cells[sl]], _GRAD))
        result[sl] = (det @ _INVERSE.T) / ref[sl, None]
    return result


def adjust(x, cells, *, fixed=(), target=0.01, limit=8):
    """Return an experimental copy in SI units. Move only unprotected midside nodes.

    Minimize the sum of squared movements over a growing set of inequality
    constraints. Check the whole mesh after each solve. Intended for sparse,
    local defects, not remeshing, extrapolation or a proof of global optimality.
    """
    x, cells = _mesh(x, cells, 10)
    fixed = np.asarray(fixed)
    if fixed.ndim != 1 or (
        fixed.size and (fixed.dtype.kind not in "iu" or fixed.min() < 0 or fixed.max() >= len(x))
    ):
        raise ValueError("Invalid protected nodes")
    if not 1e-6 < target < 1 or limit < 1:
        raise ValueError("Expected 1e-6 < target < 1 and a positive budget")
    if np.intersect1d(cells[:, :4], cells[:, 4:]).size:
        raise ValueError("A vertex cannot also be a midside node")
    ref = np.linalg.det(x[cells[:, 1:4]] - x[cells[:, :1]])
    active = bounds(x, cells) < target
    y = x.copy()
    if not active.any():
        return y
    for _ in range(limit):
        ids, cols = np.where(active)
        nodes = cells[ids]
        live = np.setdiff1d(nodes[:, 4:], fixed)
        if not len(live):
            raise ValueError("All affected midside nodes are protected")
        if len(live) > 1000 or len(ids) > 2000:
            raise ValueError("Too many local defects for this dense constrained solve")
        labels = np.full(len(x), len(live))
        labels[live] = np.arange(len(live))
        rows = labels[nodes]
        weights = _INVERSE[cols] / ref[ids, None]

        # Work in micrometres, keep the determinant constraint dimensionless.
        def jacobian(z):
            y[live] = x[live] + z.reshape(-1, 3) * 1e-6
            return _jacobian(y[nodes], _GRAD)

        def fun(z):
            return np.einsum("nq,nq->n", np.linalg.det(jacobian(z)), weights) - target

        def grad(z):
            jac = jacobian(z)
            # Cofactors stay finite even when J is singular during a trial step.
            cof = np.cross(np.roll(jac, -1, axis=3), np.roll(jac, -2, axis=3), axis=2)
            g = np.einsum("nq,nqij,qaj->nai", weights, cof, _GRAD, optimize=True)
            out = np.zeros((len(ids), len(live) + 1, 3))
            out[np.arange(len(ids))[:, None], rows] = g
            return out[:, :-1].reshape(len(ids), -1) * 1e-6

        solution = minimize(
            lambda z: z @ z / 2,
            ((y[live] - x[live]) * 1e6).ravel(),
            method="SLSQP",
            jac=lambda z: z,
            constraints=[dict(type="ineq", fun=fun, jac=grad)],
            options=dict(ftol=1e-9, maxiter=100),
        )
        if not solution.success:
            raise ArithmeticError(f"Geometry adjustment failed: {solution.message}")
        y[live] = x[live] + solution.x.reshape(-1, 3) * 1e-6
        failed = bounds(y, cells) < target - 1e-7
        if not failed.any():
            return y
        active |= failed
    raise ArithmeticError("Mesh still violates the requested Jacobian margin")
