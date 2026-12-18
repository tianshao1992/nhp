"""三维线弹性装配 / Optional CPU and GPU assembly on the same T4 mesh."""

from numbers import Real

import numpy as np

from .matrices import FEMatrices


def _mesh(x, cells):
    x, cells = np.asarray(x), np.asarray(cells)
    if x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("x must contain finite real xyz coordinates of shape (n, 3)")
    if cells.ndim != 2 or cells.shape[1] != 4 or not len(cells) or cells.dtype.kind not in "iu":
        raise ValueError("cells must be a nonempty integer array of shape (m, 4)")
    if cells.min() < 0 or cells.max() >= len(x) or len(x) > np.iinfo(np.int32).max:
        raise ValueError("Expected zero-based int32 node indices within x")
    x = np.ascontiguousarray(x, dtype=np.float64)
    cells = np.ascontiguousarray(cells, dtype=np.int32)
    if not np.bincount(cells.ravel(), minlength=len(x)).all():
        raise ValueError("Every node must belong to at least one tetrahedron")
    # 6V = det[x₂ − x₁, x₃ − x₁, x₄ − x₁]. Check before either library renumbers nodes.
    vertices = x[cells]
    det = np.linalg.det(vertices[:, 1:] - vertices[:, :1])
    if not (np.isfinite(det) & (det > 0)).all():
        raise ValueError("Expected positively oriented, nondegenerate tetrahedra")
    return x, cells


def _skfem(x, cells, lam, mu, density):
    from skfem import Basis, BilinearForm, ElementTetP1, ElementVector, MeshTet, asm
    from skfem.helpers import dot
    from skfem.models.elasticity import linear_elasticity

    mesh = MeshTet(x.T.copy(), cells.T.copy(), sort_t=False)
    basis = Basis(mesh, ElementVector(ElementTetP1()), intorder=2)
    mass = asm(BilinearForm(lambda u, v, w: density * dot(u, v)), basis)
    stiffness = asm(linear_elasticity(lam, mu), basis)
    return FEMatrices(M=mass, K=stiffness)


def assemble_t4(x, cells, *, young, poisson, density, backend="skfem") -> FEMatrices:
    """装配未施加约束的 M、K / Consistent mass and isotropic stiffness before constraints.

    x contains xyz coordinates, cells contains zero-based, positively oriented T4 indices.
    每节点依次为 x、y、z 平移。Both backends return float64 SciPy CSR matrices on the CPU.
    """
    if backend not in ("skfem", "warp"):
        raise ValueError("backend must be 'skfem' or 'warp'")
    for value in (young, poisson, density):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("Material properties must be finite real scalars")
    if young <= 0 or density <= 0 or not -1 < poisson < 0.5:
        raise ValueError("Require young > 0, density > 0 and -1 < poisson < 0.5")
    x, cells = _mesh(x, cells)
    mu = float(young) / (2 * (1 + float(poisson)))
    lam = 2 * mu * float(poisson) / (1 - 2 * float(poisson))
    try:
        if backend == "skfem":
            return _skfem(x, cells, lam, mu, float(density))
        from .warp import assemble

        return assemble(x, cells, lam, mu, float(density))
    except ModuleNotFoundError as error:
        if error.name not in ("skfem", "warp"):
            raise
        package = "scikit-fem" if backend == "skfem" else "warp-lang"
        raise ModuleNotFoundError(f"backend={backend!r} requires {package}") from error
