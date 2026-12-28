"""离心预应力 / Linear prestress and initial-stress stiffness in SI units.

The spin axis is global Z. Neither spin softening nor gyroscopic terms are included.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from scipy import sparse


@contextmanager
def factor(k, solver):
    """Factor the clamped static stiffness or one positive-definite cyclic wave."""
    if solver == "pardiso":
        from nhp.fem import pardiso_sequence

        with pardiso_sequence(k.tocsr(), threads=1) as solve:
            yield solve
    elif solver == "scipy":
        from scipy.sparse.linalg import splu

        lu = splu(
            k.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0,
            options={"SymmetricMode": True},
        )
        yield lu.solve
    else:
        raise ValueError("expected scipy or pardiso")


def centrifugal(x, mass, rpm):
    """Consistent nodal body forces [N], (n,3). Rotation about Z through the origin."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or not np.isfinite(rpm):
        raise ValueError("expected finite xyz [m] and rpm")
    acceleration = x * [1, 1, 0] * (rpm * np.pi / 30) ** 2
    return (mass @ acceleration.ravel()).reshape(x.shape)


@dataclass(frozen=True)
class Preload:
    displacement: np.ndarray  # m, local Cartesian xyz before any reduction
    load: np.ndarray  # N, centrifugal body forces
    reaction: np.ndarray  # N, including forces at periodic cuts
    residual: float  # relative, only on independent degrees of freedom


def preload(x, stiffness, mass, trace, rpm, solver="scipy"):
    """静态预载 / Use a *real* zero-wave trace T, with u = T q and clamped bore."""
    if np.iscomplexobj(trace):
        raise ValueError("the static zero-wave trace must be real")
    load = centrifugal(x, mass, rpm)
    rhs = trace.T @ load.ravel()
    with factor(trace.T @ stiffness @ trace, solver) as solve:
        u = trace @ solve(rhs)
    reaction = stiffness @ u - load.ravel()
    scale = np.linalg.norm(rhs)
    error = np.linalg.norm(trace.T @ reaction) / (scale or 1.0)
    if not error < 1e-7:
        raise ArithmeticError(f"static relative residual {error:g}")
    return Preload(u.reshape(load.shape), load, reaction.reshape(load.shape), error)


def stress(gradient, young, poisson):
    """σ = λ tr(ε) I + 2μ ε, symmetric tensile-positive stress, in Pa."""
    if not (0 < young < np.inf and -1 < poisson < 0.5):
        raise ValueError("expected E > 0 and -1 < nu < 0.5")
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - 2 * poisson)
    strain = (gradient + gradient.swapaxes(-1, -2)) / 2
    volume = np.trace(strain, axis1=-2, axis2=-1)
    return lam * volume[..., None, None] * np.eye(3) + 2 * mu * strain


def gradients(x, cells):
    """Reference gradients for H20/H8 or four-point T10, matching the elastic rules."""
    width = cells.shape[1]
    if width == 10:
        from research.sector_mesh.t10 import _solid_rule

        _, derivatives = _solid_rule()
        weights = np.full(4, 1 / 24)
        nodes = cells
    elif width in (8, 20):
        from skfem import ElementHex1, ElementHexS2
        from skfem.quadrature import get_quadrature

        element = ElementHex1() if width == 8 else ElementHexS2()
        order = [6, 2, 5, 7, 1, 3, 4, 0, 18, 13, 14, 9, 10, 17, 12, 19, 15, 8, 11, 16]
        nodes = cells[:, order[:width]]
        points, weights = get_quadrature(element, 3)
        derivatives = np.stack([element.lbasis(points, i)[1].T for i in range(width)], axis=1)
    else:
        raise ValueError("Expected H8, H20 or T10 cells")
    vertices = x[nodes].transpose(0, 2, 1)
    for grad, weight in zip(derivatives, weights, strict=True):
        jac = vertices @ grad
        det = np.linalg.det(jac)
        if not np.all(det > 0):
            raise ValueError("Nonpositive reference Jacobian")
        yield nodes, grad @ np.linalg.inv(jac), det * weight


def geometric(x, cells, u, *, young, poisson, return_force=False):
    """初应力刚度 / ∫ (∇N_a)ᵀ σ ∇N_b dV times I₃ on zero-based H8, H20 or T10.

    Use 2×2×2 points, matching the elastic stiffness in nhp and the H20 study.
    With return_force=True also recover ∫ σ ∇N_a dV [N] for comparison with K u.
    """
    x, cells, u = map(np.asarray, (x, cells, u))
    if x.ndim != 2 or x.shape[1] != 3 or x.shape != u.shape or np.iscomplexobj(u):
        raise ValueError("expected equally shaped real xyz and static displacements")
    if cells.ndim != 2 or not len(cells) or cells.shape[1] not in (8, 10, 20):
        raise ValueError("expected nonempty C3D8, SOLID186 or SOLID187 connectivity")
    if cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= len(x):
        raise ValueError("expected zero-based cell indices")
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("nonfinite coordinates or displacements")
    width = cells.shape[1]
    local = np.zeros((len(cells), width, width))
    force = np.zeros_like(x, dtype=float) if return_force else None
    for nodes, g, dv in gradients(x, cells):
        displacement = u[nodes].transpose(0, 2, 1)
        sigma = stress(displacement @ g, young, poisson)
        traction = (g @ sigma) * dv[:, None, None]
        local += traction @ g.transpose(0, 2, 1)
        if return_force:
            np.add.at(force, nodes, traction)
    rows, cols = np.broadcast_arrays(nodes[:, :, None], nodes[:, None, :])
    scalar = sparse.csr_matrix(
        (local.ravel(), (rows.ravel(), cols.ravel())), shape=(len(x), len(x))
    )
    kg = sparse.kron(scalar, np.eye(3), format="csr")
    return (kg, force) if return_force else kg
