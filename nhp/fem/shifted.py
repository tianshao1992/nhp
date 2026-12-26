"""多频点共用右预条件 Krylov 空间 / One factorization for a shifted pencil."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse


@dataclass(frozen=True)
class ShiftedResult:
    x: np.ndarray
    dimension: int
    residual: float
    converged: bool


class ShiftedKrylov:
    """Solve (K − σ M) x = b for many shifts and one fixed nonzero load.

    inverse(r) solves (K − anchor M) u = r for complex vectors. Keep the
    matrices, factorization and load direction fixed throughout the sweep.
    Matrix products and true residual checks are on the host. No inverse of
    M is needed. Storage for the two complex bases is 16 n (2m + 1) bytes.
    仅适用单参数矩阵族。基耗尽时返回未收敛状态，需分段重建或直接求解。
    """

    def __init__(self, k, m, b, anchor, inverse, *, max_basis=20):
        if not issparse(k) or not issparse(m) or k.ndim != 2 or k.shape != m.shape:
            raise ValueError("Expected matching sparse K and M")
        n = k.shape[0]
        b = np.asarray(b, dtype=complex)
        if not n or k.shape != (n, n) or b.shape != (n,) or not callable(inverse):
            raise ValueError("Expected square matrices, one vector and an anchor solve")
        if isinstance(max_basis, bool) or not isinstance(max_basis, Integral) or max_basis < 1:
            raise ValueError("Expected a positive basis size")
        self.k, self.m = k.tocsr(), m.tocsr()
        self.anchor, self.inverse = complex(anchor), inverse
        self.b, self.load = b.copy(), norm(b)
        if not np.isfinite(self.anchor) or not 0 < self.load < np.inf:
            raise ValueError("Expected a finite shift and nonzero finite load")

        width = min(n, max_basis)
        self.v = np.empty((n, width + 1), dtype=complex, order="F")
        self.u = np.empty((n, width), dtype=complex, order="F")
        self.h = np.zeros((width + 1, width), dtype=complex)
        self.v[:, 0] = self.b / self.load
        self.dimension = 0
        self._limit = width

    def _extend(self):
        # Arnoldi on M P, P = (K − anchor M)⁻¹. Keep U = P V for reconstruction.
        j = self.dimension
        z = np.asarray(self.inverse(self.v[:, j]))
        if z.shape != self.b.shape or not np.isfinite(z).all():
            raise ArithmeticError("Invalid anchor solve")
        self.u[:, j] = z
        w = self.m @ self.u[:, j]
        scale = norm(w)
        basis = self.v[:, : j + 1]
        column = np.zeros(j + 1, dtype=complex)
        for _ in range(2):  # 再正交化，避免共振附近相邻方向丢失正交性。
            c = (w.conj() @ basis).conj()
            column += c
            w -= basis @ c
        self.h[: j + 1, j] = column
        length = norm(w)
        if length <= (j + 1) * np.finfo(float).eps * scale:
            self._limit = j + 1
        else:
            self.h[j + 1, j] = length
            self.v[:, j + 1] = w / length
        self.dimension += 1

    def solve(self, shift, *, rtol=1e-8):
        """Extend only when the true residual at this shift exceeds tolerance."""
        shift = complex(shift)
        if not np.isfinite(shift) or not 0 < rtol < 1:
            raise ValueError("Expected a finite shift and 0 < rtol < 1")
        if not self.dimension:
            self._extend()
        while True:
            j = self.dimension
            # (K − σ M) Uⱼ = Vⱼ₊₁ [Ī − (σ − anchor) H̄ⱼ].
            small = np.eye(j + 1, j) - (shift - self.anchor) * self.h[: j + 1, :j]
            rhs = np.zeros(j + 1)
            rhs[0] = self.load
            y = np.linalg.lstsq(small, rhs, rcond=None)[0]
            x = self.u[:, :j] @ y
            residual = norm(self.b - (self.k @ x - shift * (self.m @ x))) / self.load
            if residual <= rtol or j == self._limit:
                return ShiftedResult(x, j, float(residual), bool(residual <= rtol))
            self._extend()
