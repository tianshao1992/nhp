"""三维线弹性装配 / Consistent mass and isotropic stiffness on T4 or C3D8 meshes."""

from numbers import Real

import numpy as np

from .matrices import FEMatrices


def _jacobians(vertices):
    """在积分点检查单元方向 / Determinants before either library renumbers the nodes."""
    vertices = vertices - vertices[:, :1]
    if vertices.shape[1] == 4:
        yield np.linalg.det(vertices[:, 1:])  # 6V
        return
    # C3D8: N_i(ξ,η,ζ) = (1+ξ_i ξ)(1+η_i η)(1+ζ_i ζ) / 8.
    corners = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    )
    for point in corners / np.sqrt(3):
        x, y, z = (1 + corners * point).T
        grad = corners * np.column_stack((y * z, z * x, x * y)) / 8
        yield np.linalg.det(grad.T @ vertices)


def _mesh(x, cells, width):
    x, cells = np.asarray(x), np.asarray(cells)
    if x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("x must contain finite real xyz coordinates of shape (n, 3)")
    if cells.ndim != 2 or cells.shape[1] != width or not len(cells) or cells.dtype.kind not in "iu":
        raise ValueError(f"cells must be a nonempty integer array of shape (m, {width})")
    if cells.min() < 0 or cells.max() >= len(x) or len(x) > np.iinfo(np.int32).max:
        raise ValueError("Expected zero-based int32 node indices within x")
    x = np.ascontiguousarray(x, dtype=np.float64)
    cells = np.ascontiguousarray(cells, dtype=np.int32)
    if not np.bincount(cells.ravel(), minlength=len(x)).all():
        raise ValueError("Every node must belong to at least one element")
    if width == 8 and np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
        raise ValueError("Each H8 must contain eight distinct nodes")
    for det in _jacobians(x[cells]):
        if not (np.isfinite(det) & (det > 0)).all():
            raise ValueError("Expected a positive element Jacobian at each integration point")
    return x, cells


def _skfem(x, cells, lam, mu, density):
    from skfem import (
        Basis,
        BilinearForm,
        ElementHex1,
        ElementTetP1,
        ElementVector,
        MeshHex,
        MeshTet,
        asm,
    )
    from skfem.helpers import dot
    from skfem.models.elasticity import linear_elasticity

    if cells.shape[1] == 4:
        mesh = MeshTet(x.T.copy(), cells.T.copy(), sort_t=False)
        element, order = ElementTetP1(), 2
    else:
        # 局部节点次序转换，不改变全局编号 / C3D8 to the scikit-fem reference cube.
        nodes = cells[:, [6, 2, 5, 7, 1, 3, 4, 0]]
        mesh = MeshHex(x.T.copy(), nodes.T.copy(), sort_t=False)
        element, order = ElementHex1(), 3
    basis = Basis(mesh, ElementVector(element), intorder=order)
    mass = asm(BilinearForm(lambda u, v, w: density * dot(u, v)), basis)
    stiffness = asm(linear_elasticity(lam, mu), basis)
    return FEMatrices(M=mass, K=stiffness)


def _assemble(x, cells, width, young, poisson, density, backend, device):
    if backend not in ("skfem", "warp"):
        raise ValueError("backend must be 'skfem' or 'warp'")
    if device is None:
        device = "cpu" if backend == "skfem" else "cuda:0"
    if backend == "skfem" and device != "cpu":
        raise ValueError("scikit-fem requires device='cpu'")
    if device not in ("cpu", "cuda") and not (
        isinstance(device, str) and device.startswith("cuda:") and device[5:].isdecimal()
    ):
        raise ValueError("device must be 'cpu', 'cuda' or 'cuda:<index>'")
    for value in (young, poisson, density):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("Material properties must be finite real scalars")
    if young <= 0 or density <= 0 or not -1 < poisson < 0.5:
        raise ValueError("Require young > 0, density > 0 and -1 < poisson < 0.5")
    x, cells = _mesh(x, cells, width)
    mu = float(young) / (2 * (1 + float(poisson)))
    lam = 2 * mu * float(poisson) / (1 - 2 * float(poisson))
    try:
        if backend == "skfem":
            return _skfem(x, cells, lam, mu, float(density))
        from .warp import assemble

        return assemble(x, cells, lam, mu, float(density), device=device)
    except ModuleNotFoundError as error:
        if error.name not in ("skfem", "warp"):
            raise
        package = "scikit-fem" if backend == "skfem" else "warp-lang"
        raise ModuleNotFoundError(f"backend={backend!r} requires {package}") from error


def assemble_t4(x, cells, *, young, poisson, density, backend="skfem", device=None) -> FEMatrices:
    """线性四面体 / Unconstrained T4, zero-based positive orientation, xyz per node.

    默认 scikit-fem CPU。With backend="warp", choose device="cpu" or "cuda:0" (default).
    Both return float64 SciPy CSR matrices on the host.
    """
    return _assemble(x, cells, 4, young, poisson, density, backend, device)


def assemble_h8(x, cells, *, young, poisson, density, backend="skfem", device=None) -> FEMatrices:
    """三线性六面体 / Unconstrained H8, zero-based C3D8 ordering, 2×2×2 Gauss rule.

    每节点依次为 x、y、z 平移。Same material, device and host CSR conventions as assemble_t4.
    """
    return _assemble(x, cells, 8, young, poisson, density, backend, device)
