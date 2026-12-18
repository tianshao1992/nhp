"""Warp FEM 的 CUDA 装配 / Loaded only for assemble_t4(..., backend="warp")."""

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


def assemble(x, cells, lam, mu, density):
    """一阶形函数与一致质量 / Vector-valued linear elements on CUDA."""
    if not wp.is_cuda_available():
        raise RuntimeError("backend='warp' requires a CUDA device")
    with wp.ScopedDevice("cuda:0"):
        geometry = fem.Tetmesh(wp.array(cells, dtype=wp.int32), wp.array(x, dtype=wp.vec3d))
        space = fem.make_polynomial_space(geometry, degree=1, dtype=wp.vec3d)
        domain = fem.Cells(geometry)
        fields = dict(u=fem.make_trial(space, domain=domain), v=fem.make_test(space, domain=domain))
        mass = fem.integrate(inertia, fields=fields, values=dict(density=density))
        stiffness = fem.integrate(elasticity, fields=fields, values=dict(lam=lam, mu=mu))
        return FEMatrices(M=_csr(mass), K=_csr(stiffness))
