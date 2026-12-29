"""Warp FEM 的 CPU / CUDA 装配 / Loaded only for backend="warp"."""

import numpy as np
import warp as wp
import warp.fem as fem
from scipy.sparse import bsr_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

from .matrices import FEMatrices
from .pcg import rigid_body_modes


def _supports(x, cells, fixed):
    fixed = np.asarray(fixed)
    if (
        fixed.ndim != 1
        or fixed.dtype.kind not in "iu"
        or not 6 <= fixed.size < x.size
        or fixed.min() < 0
        or fixed.max() >= x.size
        or np.unique(fixed).size != fixed.size
    ):
        raise ValueError("Expected distinct fixed DOFs in range and at least one free DOF")
    # Connectivity only. Test rigid motions separately on disconnected solids.
    rows = np.repeat(cells[:, 0], cells.shape[1] - 1)
    cols = cells[:, 1:].ravel()
    graph = csr_matrix((np.ones(rows.size, bool), (rows, cols)), shape=(len(x), len(x)))
    count, labels = connected_components(graph, directed=False)
    fixed = fixed.astype(np.intp)
    groups = labels[fixed // 3]
    if np.any(np.bincount(groups, minlength=count) < 6):
        raise ValueError("Each solid needs at least six independent constraints")
    for group in range(count):
        f = fixed[groups == group]
        nodes, inverse = np.unique(f // 3, return_inverse=True)
        basis = rigid_body_modes(x[nodes])[3 * inverse + f % 3]
        if np.linalg.matrix_rank(basis) < 6:
            raise ValueError("Constraints leave a rigid-body motion")
    mask = np.zeros(x.size, dtype=bool)
    mask[fixed] = True
    return mask


@fem.integrand
def inertia(s: fem.Sample, u: fem.Field, v: fem.Field, density: wp.float64):
    return density * wp.dot(u(s), v(s))


@fem.integrand
def elasticity(s: fem.Sample, u: fem.Field, v: fem.Field, lam: wp.float64, mu: wp.float64):
    shear = wp.ddot(fem.D(u, s), fem.D(v, s))
    return lam * fem.div(u, s) * fem.div(v, s) + wp.float64(2.0) * mu * shear


def _csr(a):
    """只传回有效 3×3 块 / Copy assembled node blocks back to the SciPy boundary."""
    offsets = a.offsets.numpy()
    n = int(offsets[-1])
    data = a.values[:n].numpy(), a.columns[:n].numpy(), offsets
    result = bsr_matrix(data, shape=a.shape).tocsr()
    result.eliminate_zeros()
    return result


def _blocks(x, cells, lam, mu, density, *, device):
    """一阶单元与一致质量 / Use double precision on the selected device."""
    if device != "cpu" and not wp.is_cuda_available():
        raise RuntimeError(f"device={device!r} requires CUDA. Use device='cpu' for Warp CPU.")
    with wp.ScopedDevice(device):
        mesh, order = (fem.Tetmesh, 2) if cells.shape[1] == 4 else (fem.Hexmesh, 3)
        geometry = mesh(wp.array(cells, dtype=wp.int32), wp.array(x, dtype=wp.vec3d))
        space = fem.make_polynomial_space(geometry, degree=1, dtype=wp.vec3d)
        domain = fem.Cells(geometry)
        # 三线性 H8 采用每方向两点 / On a cube, order three gives eight Gauss points.
        quadrature = fem.RegularQuadrature(domain, order=order)
        fields = dict(u=fem.make_trial(space, domain=domain), v=fem.make_test(space, domain=domain))
        mass = None
        if density is not None:
            mass = fem.integrate(
                inertia, fields=fields, quadrature=quadrature, values=dict(density=density)
            )
        stiffness = fem.integrate(
            elasticity, fields=fields, quadrature=quadrature, values=dict(lam=lam, mu=mu)
        )
        return mass, stiffness


def assemble(x, cells, lam, mu, density, *, device="cuda:0"):
    mass, stiffness = _blocks(x, cells, lam, mu, density, device=device)
    return FEMatrices(M=_csr(mass), K=_csr(stiffness))
