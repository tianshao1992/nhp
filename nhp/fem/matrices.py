"""有限元矩阵与谐波模型的边界 / Sparse FE matrices and the dense HB model."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix, issparse

from nhp import Model


def _real_matrix(values, name):
    """拒绝复数和非有限值 / Never silently discard the imaginary part."""
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    matrix = csr_matrix(values, dtype=np.float64)
    if not matrix.has_canonical_format:
        matrix = matrix.copy()
        matrix.sum_duplicates()
    if not np.isfinite(matrix.data).all():
        raise ValueError(f"{name} must be finite")
    return matrix


@dataclass(kw_only=True)
class FEMatrices:
    """有限元实矩阵 / Real matrices in one common equation order.

    dofs[i] = (node, component) identifies physical row i, if known.
    未提供阻尼时 C = 0。Missing damping means an undamped system.
    """

    M: csr_matrix
    K: csr_matrix
    C: csr_matrix | None = None
    dofs: tuple[tuple[int, int | str], ...] | None = None

    def __post_init__(self):
        self.M = _real_matrix(self.M, "M")
        self.K = _real_matrix(self.K, "K")
        n = self.M.shape[0]
        self.C = csr_matrix((n, n)) if self.C is None else _real_matrix(self.C, "C")
        if n == 0 or any(a.shape != (n, n) for a in (self.M, self.C, self.K)):
            raise ValueError("M, C and K must be nonempty square matrices of the same size")
        if self.dofs is not None:
            self.dofs = tuple((node, component) for node, component in self.dofs)
            if len(self.dofs) != n or len(set(self.dofs)) != n:
                raise ValueError("provide one unique (node, component) pair per matrix row")

    def index(self, node, component):
        """节点自由度 → 从零开始的方程号 / Map a physical DOF to a zero-based row."""
        if self.dofs is None:
            raise ValueError("no physical DOF map is available for these coordinates")
        return self.dofs.index((node, component))

    def restrict(self, free):
        """消除零位移约束 / Keep the free equations in the specified order."""
        rows = np.asarray(free)
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or not len(rows)
            or rows.min() < 0
            or rows.max() >= self.K.shape[0]
            or np.unique(rows).size != len(rows)
        ):
            raise ValueError("expected distinct zero-based free DOFs")

        def select(a):
            return a[rows][:, rows]

        labels = None if self.dofs is None else tuple(self.dofs[i] for i in rows)
        return FEMatrices(M=select(self.M), C=select(self.C), K=select(self.K), dofs=labels)

    def project(self, basis):
        """Galerkin 降阶 / x = V q, Aᵣ = Vᵀ A V for A in {M, C, K}.

        Reduced coordinates do not inherit the original physical DOF labels.
        """
        if issparse(basis):
            v = _real_matrix(basis, "basis")
        else:
            if np.iscomplexobj(basis) or not np.isfinite(basis).all():
                raise ValueError("basis must be real and finite")
            v = np.asarray(basis, dtype=np.float64)
        if v.ndim != 2 or v.shape[0] != self.M.shape[0] or not 0 < v.shape[1] <= v.shape[0]:
            raise ValueError("basis must have shape (number of equations, reduced dimension)")
        return FEMatrices(M=v.T @ (self.M @ v), K=v.T @ (self.K @ v), C=v.T @ (self.C @ v))

    def to_model(self, *, max_matrix_bytes=256 * 1024**2, device="cpu"):
        """生成稠密模型 / Bound the size of a single float64 Fourier matrix.

        The solver needs several such matrices. This is not a total memory budget.
        """
        if not isinstance(max_matrix_bytes, Integral) or max_matrix_bytes < 1:
            raise ValueError("max_matrix_bytes must be a positive integer")
        size = self.M.shape[0]
        if 8 * size**2 > max_matrix_bytes:
            raise MemoryError(
                f"one {size} x {size} physical matrix needs {8 * size**2:,} bytes. "
                "Project the FE model first or explicitly increase max_matrix_bytes."
            )
        return Model(
            M=self.M.toarray(),
            C=self.C.toarray(),
            K=self.K.toarray(),
            device=device,
            max_matrix_bytes=max_matrix_bytes,
        )
