"""旋转平衡与切线 / Total Lagrangian small elastic strains, finite rotations, SI units."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import sparse

from research.mistuning.prestress import factor, gradients, stress


def tangent(x, cells, u, *, young, poisson, thermal=0.0):
    """Green strain minus uniform free thermal strain, second Piola stress, consistent tangent."""
    x, cells, u = map(np.asarray, (x, cells, u))
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or x.shape != u.shape
        or x.dtype.kind not in "fiu"
        or u.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Expected real, finite xyz and displacements with the same shape")
    if (
        cells.ndim != 2
        or not cells.size
        or cells.dtype.kind not in "iu"
        or cells.min() < 0
        or cells.max() >= len(x)
    ):
        raise ValueError("Expected nonempty zero-based connectivity")
    if not (0 < young < np.inf and -1 < poisson < 0.5 and np.isfinite(thermal)):
        raise ValueError("Invalid elastic material or thermal strain")
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - 2 * poisson)
    eye = np.eye(3)
    width = cells.shape[1]
    local = np.zeros((len(cells), width, 3, width, 3))
    internal = np.zeros_like(x, dtype=float)
    for nodes, g, w in gradients(x, cells):
        F = eye + u[nodes].transpose(0, 2, 1) @ g
        if not np.all(np.linalg.det(F) > 0):
            raise ValueError("Nonpositive deformation Jacobian")
        Ft = F.transpose(0, 2, 1)
        strain = 0.5 * (Ft @ F - eye) - thermal * eye
        S = stress(strain, young, poisson)
        np.add.at(internal, nodes, (g @ S @ Ft) * w[:, None, None])
        h = g @ Ft
        gt = g.transpose(0, 2, 1)
        local += w[:, None, None, None, None] * (
            lam * np.einsum("nai,nbj->naibj", h, h)
            + mu * np.einsum("naj,nbi->naibj", h, h)
            + mu * np.einsum("nab,nij->naibj", g @ gt, F @ Ft)
            + np.einsum("nab,ij->naibj", g @ S @ gt, eye)
        )
    ids = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(cells), -1)
    rows, cols = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
    k = sparse.csr_matrix((local.ravel(), (rows.ravel(), cols.ravel())), shape=(x.size,) * 2)
    return k, internal.ravel()


@dataclass
class State:
    displacement: np.ndarray
    stiffness: object
    history: list


def equilibrium(
    x,
    cells,
    mass,
    trace,
    *,
    young,
    poisson,
    speed,
    axis=2,
    thermal=0.0,
    load=None,
    steps=2,
    limit=12,
    tol=1e-8,
    solver="scipy",
    predictor=True,
):
    """Solve Tᵀ[f_int(u) − Ω² M P(x+u) − f] = 0 with fixed reference pressure.

    speed in rad/s. Ramp centrifugal acceleration, dead load and thermal strain.
    Fixed linear ties and a real zero-wave trace are assumed throughout.
    """
    if (
        not isinstance(axis, Integral)
        or isinstance(axis, bool)
        or axis not in (0, 1, 2)
        or any(not isinstance(j, Integral) or isinstance(j, bool) or j < 1 for j in (steps, limit))
        or not np.isfinite([speed, thermal, tol]).all()
        or tol <= 0
        or np.iscomplexobj(trace)
        or np.iscomplexobj(mass)
        or mass.shape != (x.size, x.size)
        or trace.shape[0] != x.size
    ):
        raise ValueError("Invalid rotation, tolerances or static trace")
    plane = np.ones(3)
    plane[axis] = 0.0
    soft = speed**2 * mass @ sparse.diags(np.tile(plane, len(x)))
    external = soft @ x.ravel()
    if load is not None:
        force = np.asarray(load)
        if (
            force.shape not in (x.shape, (x.size,))
            or force.dtype.kind not in "fiu"
            or not np.isfinite(force).all()
        ):
            raise ValueError("Expected one real static force per physical coordinate")
        external += force.ravel()
    u = np.zeros(x.size)
    history = []
    if predictor:
        previous, _ = tangent(x, cells, u.reshape(x.shape), young=young, poisson=poisson)
    for i in range(1, steps + 1):
        a = i / steps
        residuals = []
        for _ in range(limit):
            k, internal = tangent(
                x, cells, u.reshape(x.shape), young=young, poisson=poisson, thermal=a * thermal
            )
            k = k - a * soft
            r = trace.T @ (internal - a * (external + soft @ u))
            if not residuals:
                scale = max(np.linalg.norm(a * (trace.T @ external)), np.linalg.norm(r), 1.0)
            residuals.append(float(np.linalg.norm(r) / scale))
            if residuals[-1] <= tol:
                break
            # An unrelaxed temperature change may make the trial tangent indefinite.
            # Use the last equilibrated tangent only for the first increment.
            jac = previous if predictor and len(residuals) == 1 else k
            with factor(trace.T @ jac @ trace, solver) as solve:
                u -= trace @ solve(r)
        else:
            raise ArithmeticError(f"Step {i} failed: {residuals}")
        history.append(residuals)
        previous = k
    return State(u.reshape(x.shape), k, history)
