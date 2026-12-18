"""Warp FEM 的 CPU / CUDA 装配 / Loaded only for backend="warp"."""

import warp as wp
import warp.fem as fem
from scipy.sparse import bsr_matrix

from .matrices import FEMatrices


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


def assemble(x, cells, lam, mu, density, *, device="cuda:0"):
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
        mass = fem.integrate(
            inertia, fields=fields, quadrature=quadrature, values=dict(density=density)
        )
        stiffness = fem.integrate(
            elasticity, fields=fields, quadrature=quadrature, values=dict(lam=lam, mu=mu)
        )
        return FEMatrices(M=_csr(mass), K=_csr(stiffness))
