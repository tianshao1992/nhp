"""平滑聚合预条件器 / Fixed symmetric V-cycle for real SPD systems."""

import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular

from ._nodal import nodal_jacobi

_COARSE = 96


def _hierarchy(a, candidates, *, owned=False, nodal=False):
    from pyamg import smoothed_aggregation_solver

    if not sparse.issparse(a) or a.format != "csr" or a.dtype.kind not in "fiu":
        raise TypeError("Expected a real SciPy CSR matrix")
    n = a.shape[0]
    # PCG already owns a private fine operator. Do not mutate a shared CSR
    # when canonicalization or removal of stored zeros changes its buffers.
    clean = owned and a.has_canonical_format and np.count_nonzero(a.data) == a.nnz
    a = sparse.csr_array(a, dtype=float, copy=not clean)
    if not clean:
        a.sum_duplicates()
        a.eliminate_zeros()
    if not n or a.shape != (n, n) or not np.isfinite(a.data).all():
        raise ValueError("Expected a finite nonempty square matrix")
    if np.any(a.diagonal() <= 0) or (a - a.T).nnz:
        raise ValueError("Expected symmetric stiffness with positive diagonal")

    width = 1
    if candidates is not None:
        b = np.asarray(candidates)
        if b.ndim == 1:
            b = b[:, None]
        if b.ndim != 2 or b.shape[0] != n or not 1 <= b.shape[1] <= min(n, _COARSE):
            raise ValueError("Expected near-nullspace columns of shape (n, k)")
        if b.dtype.kind not in "fiu" or not np.isfinite(b).all():
            raise ValueError("Expected finite real near-nullspace candidates")
        candidates, width = b.astype(float), b.shape[1]

    if nodal:
        if n % 3 or width not in (3, 6):
            raise ValueError("Elastic AMG needs xyz triples and three or six candidates")
        # Aggregate complete nodes. Keep the fine tentative basis local to its
        # aggregate: smoothing it explicitly can multiply interpolation storage.
        a = a.tobsr(blocksize=(3, 3))
    jacobi = ("jacobi", {"weighting": "local"})
    # 局部行和避免随机谱估计 / PyAMG counts coarse blocks, not scalar unknowns.
    return smoothed_aggregation_solver(
        a,
        B=candidates,
        symmetry="symmetric",
        # Standard aggregation only reads the fine CSR graph (theta=0).
        # 粗层可能采用 BSR，保留按块构图。Skip a second fine strength matrix.
        strength="symmetric" if nodal else [None, "symmetric"],
        smooth=[None, jacobi] if nodal else jacobi,
        **({"improve_candidates": None} if nodal else {}),
        presmoother=None,
        postsmoother=None,
        max_coarse=_COARSE // width,
        max_levels=20,
    ).levels


def _coarse_factor(a):
    """L⁻¹ for the small coarse solve A = L Lᵀ. 仅末层转稠密。"""
    n = a.shape[0]
    if n > _COARSE:
        raise ValueError("Aggregation stalled before reaching a small coarse grid")
    dense = a.toarray()
    # Locally absent candidate columns have zero prolongation and zero RHS.
    absent = dense.diagonal() == 0
    dense[absent, absent] = 1
    lower = np.linalg.cholesky(0.5 * (dense + dense.T))
    return solve_triangular(lower, np.eye(n), lower=True)


def multigrid(
    a, *, candidates=None, cuda=False, nodal=False, additive=False, block=False, _fine=None
):
    """Return M(r) for float64 NumPy or CuPy residual vectors and column blocks.

    调用方保证 A 实对称正定，先消除自由刚体模态。可提供近零空间列 B。
    nodal=True groups xyz triples and fits 3 or 6 local modes without
    smoothing the first transfer. Subsequent transfers are smoothed.
    PyAMG builds P and PᵀAP once on CPU. All V-cycle operations stay on one
    device. For W = (4/3) diag(|A| 1)⁻¹, ρ(WA) ≤ ‖WA‖∞ ≤ 4/3 < 2.
    The paired smoothing contribution 2W − WAW is positive definite.
    additive=True replaces only the finest pair by D⁻¹ + ½ P M_c Pᵀ.
    省去两次最细层稀疏乘法，可能增加迭代步数。小型单层问题仍直接求解。
    block=True keeps the V-cycle but uses damped 3×3 inverses on the fine grid.
    """
    if block and (not nodal or additive):
        raise ValueError("Block smoothing requires a nodal multiplicative cycle")
    if cuda:
        import cupy as xp
        from cupyx.scipy.sparse import csr_matrix
    else:
        xp, csr_matrix = np, sparse.csr_matrix

    hierarchy = _hierarchy(a, candidates, owned=_fine is not None, nodal=nodal)
    n = a.shape[0]
    inverse = xp.asarray(_coarse_factor(hierarchy[-1].A))
    levels = []
    fine = None
    for i, level in enumerate(hierarchy[:-1]):
        p = sparse.csr_matrix(level.P)
        p.eliminate_zeros()
        p.sort_indices()
        prolong, restrict = csr_matrix(p), csr_matrix(p.T.tocsr())
        if i == 0 and additive:
            # Positive diagonal covers even nodes without a coarse representative.
            fine = prolong, restrict, xp.asarray(1.0 / a.diagonal())
            continue
        matrix = sparse.csr_matrix(a if i == 0 and _fine is not None else level.A)
        if i:
            matrix = 0.5 * (matrix + matrix.T)  # Galerkin roundoff
        matrix.sort_indices()
        if i == 0 and block:
            w = nodal_jacobi(matrix, matrix.diagonal(), xp, graph=level.A)
        else:
            row_sum = np.asarray(abs(matrix).sum(axis=1)).ravel()
            w = np.divide(4 / 3, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
            w = xp.asarray(w)
        # Reuse PCG's fine CSR, the largest matrix on the device.
        operator = _fine if i == 0 and _fine is not None else csr_matrix(matrix)
        levels.append((operator, prolong, restrict, w))

    def smooth(w, r, *, out=None):
        if callable(w):
            return w(r)
        return xp.multiply(w if r.ndim == 1 else w[:, None], r, out=out)

    def apply(r):
        if (
            not isinstance(r, xp.ndarray)
            or r.ndim not in (1, 2)
            or len(r) != n
            or not r.size
            or r.dtype != np.float64
        ):
            raise TypeError("Expected a float64 vector or nonempty block on the configured backend")
        if fine is not None:
            prolong, restrict, diagonal = fine
            original = r
            r = restrict @ r
        saved = []
        for matrix, _, restrict, w in levels:
            x = smooth(w, r)
            # Reuse private buffers only. 保留原残差，不跨调用共享工作数组。
            defect = matrix @ x
            xp.subtract(r, defect, out=defect)
            saved.append((x, defect))
            r = restrict @ defect
        correction = inverse.T @ (inverse @ r)
        for matrix, p, _, w in reversed(levels):
            x, defect = saved.pop()
            error = p @ correction
            defect -= matrix @ error
            x += error
            x += smooth(w, defect, out=defect)
            correction = x
        if fine is not None:
            correction *= 0.5
            correction = prolong @ correction
            if original.ndim == 2:
                diagonal = diagonal[:, None]
            correction += diagonal * original
        return correction

    return apply
