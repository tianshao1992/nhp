"""多频点共用右预条件 Krylov 空间 / One factorization for a shifted pencil."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse

from .residual import _pencil_residual


def _roundoff_scale(a):
    """Estimate sparse product roundoff per unit 2-norm, without cancellation."""
    if not a.nnz:
        return 0.0
    # || |A| ||₂ ≤ max |aᵢⱼ| sqrt(max row width × max column height).
    # Stored duplicates count separately. Allow for complex products and sums.
    rows = int(np.diff(a.indptr).max())
    cols = int(np.bincount(a.indices).max())
    largest = float(np.abs(a.data.astype(np.result_type(a.dtype, float), copy=False)).max())
    return 8 * np.finfo(float).eps * (rows + 4) * np.sqrt(rows * cols) * largest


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
        self._k_error, self._m_error = _roundoff_scale(self.k), _roundoff_scale(self.m)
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

    def _project(self, shift):
        # (K − σ M) Uⱼ = Vⱼ₊₁ [Ī − (σ − anchor) H̄ⱼ].
        j = self.dimension
        small = np.eye(j + 1, j) - (shift - self.anchor) * self.h[: j + 1, :j]
        rhs = np.zeros(j + 1)
        rhs[0] = self.load
        return small, rhs, np.linalg.lstsq(small, rhs, rcond=None)[0]

    def _check(self, shift, x, residual, rtol):
        value = norm(residual) / self.load
        # Near resonance, both a zero and a large computed residual can be
        # misleading. Only replay columns close to the decision at this scale.
        error = (self._k_error + abs(shift) * self._m_error) * (norm(x) / self.load)
        if abs(value - rtol) <= error + 8 * np.finfo(float).eps:
            value = norm(_pencil_residual(self.k, self.m, shift, x, self.b)) / self.load
        return float(value)

    def solve(self, shift, *, rtol=1e-8):
        """Extend only when the true residual at this shift exceeds tolerance."""
        shift = complex(shift)
        if not np.isfinite(shift) or not 0 < rtol < 1:
            raise ValueError("Expected a finite shift and 0 < rtol < 1")
        if not self.dimension:
            self._extend()
        while True:
            j = self.dimension
            _, _, y = self._project(shift)
            x = self.u[:, :j] @ y
            r = self.b - (self.k @ x - shift * (self.m @ x))
            residual = self._check(shift, x, r, rtol)
            if residual <= rtol or j == self._limit:
                return ShiftedResult(x, j, float(residual), bool(residual <= rtol))
            self._extend()

    def solve_many(self, shifts, *, rtol=1e-8, block=8):
        """Yield checked solutions in shift order with blocked field reconstruction.

        One load, one fixed anchor. A reduced residual only schedules checks.
        The original sparse equations decide convergence, also after basis
        exhaustion. A group can extend the basis before its first result is
        yielded. Each result reports the dimension used for that field.
        Additional large arrays use about 3 × n × block complex entries plus
        small projected workspaces. Retained output vectors are independent.
        """
        shifts = np.asarray(shifts, dtype=complex)
        if shifts.ndim != 1 or not np.isfinite(shifts).all() or not 0 < rtol < 1:
            raise ValueError("Expected finite shifts and 0 < rtol < 1")
        if isinstance(block, bool) or not isinstance(block, Integral) or block < 1:
            raise ValueError("Expected a positive integer block size")
        for i in range(0, len(shifts), block):
            yield from self._group(shifts[i : i + block], rtol)

    def _group(self, shifts, rtol):
        if not self.dimension:
            self._extend()
        coeff = np.zeros((self.u.shape[1], len(shifts)), dtype=complex)
        dimensions = []
        for col, shift in enumerate(shifts):
            while True:
                j = self.dimension
                small, rhs, y = self._project(shift)
                if j == self._limit or norm(rhs - small @ y) / self.load <= rtol:
                    coeff[:j, col] = y
                    dimensions.append(j)
                    break
                self._extend()

        # Later extensions leave the first j columns intact. Pad shorter y with zero.
        x = self.u[:, : self.dimension] @ coeff[: self.dimension]
        residual = self.m @ x
        residual *= shifts
        residual -= self.k @ x
        residual += self.b[:, None]
        for col, shift in enumerate(shifts):
            value = self._check(shift, x[:, col], residual[:, col], rtol)
            if value > rtol and dimensions[col] < self._limit:
                # Inexact inverse or accumulated Arnoldi error. Keep true checks.
                yield self.solve(shift, rtol=rtol)
            else:
                yield ShiftedResult(
                    x[:, col].copy(), dimensions[col], float(value), bool(value <= rtol)
                )
