"""多频点共用右预条件 Krylov 空间 / One factorization for a shifted pencil."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.linalg import norm
from scipy.sparse import csr_matrix, issparse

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


def _apply(basis, coeff):
    """Do not cast an entire real n by j basis to match complex coefficients."""
    if np.iscomplexobj(basis):
        return basis @ coeff
    result = np.empty((basis.shape[0], *coeff.shape[1:]), dtype=complex)
    result.real = basis @ coeff.real
    result.imag = basis @ coeff.imag
    return result


def _majorant(a):
    # abs(a) could combine duplicates before taking absolute values. Keep
    # the individual products, even for opposite entries at one coordinate.
    values = np.abs(a.data.astype(np.result_type(a.dtype, float), copy=False))
    matrix = csr_matrix((values, a.indices, a.indptr), shape=a.shape, copy=False)
    weight = 8 * np.finfo(float).eps * (np.diff(a.indptr).astype(float) + 4)
    return weight, matrix


@dataclass(frozen=True)
class ShiftedResult:
    x: np.ndarray
    dimension: int
    residual: float
    converged: bool
    refinements: int = 0


class ShiftedKrylov:
    """Solve (K − σ M) x = b for many shifts and one fixed nonzero load.

    inverse(r) solves (K − anchor M) u = r for complex vectors. Keep the
    matrices, factorization and load direction fixed throughout the sweep.
    Products and checks default to the host. With cuda_replay=True and real
    K, M, try a compensated CUDA screen for cancellation-sensitive decisions.
    The first such check caches both CSR matrices and the load on the active
    device. Ambiguous decisions and refinement still use host summation.
    Keep the matrices unchanged. CuPy is optional for the default. No inverse of
    M is needed. Storage for the two complex bases is 16 n (2m + 1) bytes.
    With real_basis=True, K, M, b, the anchor and its inverse are real.
    This halves basis storage and allows real sparse factors to receive
    real vectors directly. Target shifts and solutions can still be complex.
    At the basis limit, a failed cancellation-sensitive check permits up to
    refine_steps projected corrections. Only strict improvements are retained.
    仅适用单参数矩阵族。校正后仍超差则返回未收敛状态，需分段重建或直接求解。
    """

    def __init__(
        self,
        k,
        m,
        b,
        anchor,
        inverse,
        *,
        max_basis=20,
        refine_steps=2,
        real_basis=False,
        cuda_replay=False,
    ):
        if not issparse(k) or not issparse(m) or k.ndim != 2 or k.shape != m.shape:
            raise ValueError("Expected matching sparse K and M")
        n = k.shape[0]
        b = np.asarray(b, dtype=complex)
        if not n or k.shape != (n, n) or b.shape != (n,) or not callable(inverse):
            raise ValueError("Expected square matrices, one vector and an anchor solve")
        if isinstance(max_basis, bool) or not isinstance(max_basis, Integral) or max_basis < 1:
            raise ValueError("Expected a positive basis size")
        if (
            isinstance(refine_steps, bool)
            or not isinstance(refine_steps, Integral)
            or refine_steps < 0
        ):
            raise ValueError("Expected a nonnegative refinement count")
        self.refine_steps = int(refine_steps)
        if not isinstance(cuda_replay, bool):
            raise ValueError("Expected a boolean cuda_replay option")
        if cuda_replay and (k.dtype.kind not in "fiu" or m.dtype.kind not in "fiu"):
            raise ValueError("CUDA replay requires real K and M")
        self._cuda_replay = cuda_replay
        self._screen = None
        self._cuda_checks = self._cuda_fallbacks = 0
        self.k, self.m = k.tocsr(), m.tocsr()
        self._k_error, self._m_error = _roundoff_scale(self.k), _roundoff_scale(self.m)
        self._majorants = None
        self.anchor, self.inverse = complex(anchor), inverse
        self.b, self.load = b.copy(), norm(b)
        if not np.isfinite(self.anchor) or not 0 < self.load < np.inf:
            raise ValueError("Expected a finite shift and nonzero finite load")

        if not isinstance(real_basis, bool):
            raise ValueError("Expected a boolean real_basis option")
        if real_basis and (
            self.anchor.imag or b.imag.any() or k.dtype.kind == "c" or m.dtype.kind == "c"
        ):
            raise ValueError("A real basis requires real K, M, load and anchor")
        dtype = float if real_basis else complex
        width = min(n, max_basis)
        self.v = np.empty((n, width + 1), dtype=dtype, order="F")
        self.u = np.empty((n, width), dtype=dtype, order="F")
        self.h = np.zeros((width + 1, width), dtype=dtype)
        self.v[:, 0] = (self.b.real if real_basis else self.b) / self.load
        self.dimension = 0
        self._limit = width

    def _extend(self):
        # Arnoldi on M P, P = (K − anchor M)⁻¹. Keep U = P V for reconstruction.
        j = self.dimension
        z = np.asarray(self.inverse(self.v[:, j]))
        if z.shape != self.b.shape or not np.isfinite(z).all():
            raise ArithmeticError("Invalid anchor solve")
        if np.isrealobj(self.u) and np.iscomplexobj(z):
            raise ArithmeticError("Expected real values from the anchor solve")
        self.u[:, j] = z
        w = self.m @ self.u[:, j]
        scale = norm(w)
        basis = self.v[:, : j + 1]
        column = np.zeros(j + 1, dtype=self.h.dtype)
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

    def _projected_matrix(self, shift):
        # (K − σ M) Uⱼ = Vⱼ₊₁ [Ī − (σ − anchor) H̄ⱼ].
        j = self.dimension
        return np.eye(j + 1, j) - (shift - self.anchor) * self.h[: j + 1, :j]

    def _project(self, shift):
        j = self.dimension
        small = self._projected_matrix(shift)
        rhs = np.zeros(j + 1)
        rhs[0] = self.load
        return small, rhs, np.linalg.lstsq(small, rhs, rcond=None)[0]

    def _refine(self, shift, x, defect, value, rtol):
        j = self.dimension
        small = self._projected_matrix(shift)
        # At Arnoldi breakdown no final orthogonal vector was stored.
        width = j + int(self.h[j, j - 1] != 0)
        rhs = np.zeros(j + 1, dtype=complex)
        accepted = 0
        for _ in range(self.refine_steps):
            if np.isrealobj(self.v):
                rhs[:width] = _apply(self.v[:, :width].T, defect)
            else:
                rhs[:width] = (defect.conj() @ self.v[:, :width]).conj()
            try:
                y = np.linalg.lstsq(small, rhs, rcond=None)[0]
                candidate = x + _apply(self.u[:, :j], y)
                if not np.isfinite(candidate).all() or np.array_equal(candidate, x):
                    break
                r = _pencil_residual(self.k, self.m, shift, candidate, self.b)
            except (np.linalg.LinAlgError, ArithmeticError):
                break
            updated = norm(r, check_finite=False) / self.load
            if not updated < value:
                break
            x, defect, value = candidate, r, updated
            accepted += 1
            if value <= rtol:
                break
        return ShiftedResult(x, j, float(value), bool(value <= rtol), accepted)

    def _needs_replay(self, shift, x, gap):
        # One stiff but almost stationary support can dominate the global
        # scale. Only then pay for componentwise absolute sparse products.
        floor = 8 * np.finfo(float).eps
        error = (self._k_error + abs(shift) * self._m_error) * (norm(x) / self.load)
        if gap > error + floor:
            return False
        if self._majorants is None:
            self._majorants = _majorant(self.k), _majorant(self.m)
        (wk, k), (wm, m) = self._majorants
        u = np.abs(x)
        envelope = wk * (k @ u) + abs(shift) * (wm * (m @ u))
        local = norm(envelope, check_finite=False) / self.load
        return not gap > local + floor

    @property
    def cuda_checks(self):
        """Count compensated CUDA screens used for convergence decisions."""
        return self._cuda_checks

    @property
    def cuda_fallbacks(self):
        """Count rejected screens. Refinement goes directly to the host."""
        return self._cuda_fallbacks

    def _replay(self, shift, x, target):
        if self._cuda_replay and target is not None:
            if self._screen is None:
                from ._cuda_replay import _CudaReplay

                self._screen = _CudaReplay(self.k, self.m, self.b)
            defect = self._screen.screen(shift, x, target)
            if defect is not None:
                self._cuda_checks += 1
                return defect
            self._cuda_fallbacks += 1
            # Resolve ties and extreme scales with the full CPU summation.
            target = None
        return _pencil_residual(self.k, self.m, shift, x, self.b, target=target)

    def _check(self, shift, x, residual, rtol, dimension):
        value = norm(residual) / self.load
        # Near resonance, both a zero and a large computed residual can be
        # misleading. Only replay columns close to the decision at this scale.
        if self._needs_replay(shift, x, abs(value - rtol)):
            # Corrections compare strict improvements, so start those with
            # the same full summation used for every subsequent candidate.
            target = None if dimension == self._limit and self.refine_steps else rtol * self.load
            defect = self._replay(shift, x, target)
            value = norm(defect) / self.load
            if value > rtol and dimension == self._limit and self.refine_steps:
                return self._refine(shift, x, defect, value, rtol)
        return ShiftedResult(x, dimension, float(value), bool(value <= rtol))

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
            x = _apply(self.u[:, :j], y)
            r = self.b - (self.k @ x - shift * (self.m @ x))
            result = self._check(shift, x, r, rtol, j)
            if result.converged or j == self._limit:
                return result
            self._extend()

    def solve_many(self, shifts, *, rtol=1e-8, block=8, enrich=False):
        """Yield checked solutions in shift order with blocked field reconstruction.

        One load, one fixed anchor. A reduced residual only schedules checks.
        The original sparse equations decide convergence, also after basis
        exhaustion. A group can extend the basis before its first result is
        yielded. Each result reports the dimension used for that field.
        With enrich=True, reproject early columns in the larger space built
        for the rest of this block before reconstructing fields. No extra
        anchor solves are needed for reprojection. If the larger space fails
        the physical check, retry the original prefix. Check outputs separately.
        Additional large arrays use about 3 × n × block complex entries plus
        small projected workspaces. Retained output vectors are independent.
        """
        shifts = np.asarray(shifts, dtype=complex)
        if shifts.ndim != 1 or not np.isfinite(shifts).all() or not 0 < rtol < 1:
            raise ValueError("Expected finite shifts and 0 < rtol < 1")
        if isinstance(block, bool) or not isinstance(block, Integral) or block < 1:
            raise ValueError("Expected a positive integer block size")
        if not isinstance(enrich, bool):
            raise ValueError("Expected a boolean enrich option")
        for i in range(0, len(shifts), block):
            yield from self._group(shifts[i : i + block], rtol, enrich)

    def _group(self, shifts, rtol, enrich):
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

        # Later extensions leave the first j columns intact. Retain their
        # original coefficients in case an inexact inverse spoils a larger fit.
        prefixes = {}
        if enrich:
            for col, j in enumerate(dimensions):
                if j == self.dimension:
                    continue
                try:
                    _, _, y = self._project(shifts[col])
                except np.linalg.LinAlgError:
                    continue
                if np.isfinite(y).all():
                    prefixes[col] = coeff[:j, col].copy()
                    coeff[: self.dimension, col] = y
                    dimensions[col] = self.dimension

        x = _apply(self.u[:, : self.dimension], coeff[: self.dimension])
        residual = self.m @ x
        residual *= shifts
        residual -= self.k @ x
        residual += self.b[:, None]
        for col, shift in enumerate(shifts):
            result = self._check(shift, x[:, col].copy(), residual[:, col], rtol, dimensions[col])
            if not result.converged and col in prefixes:
                y = prefixes[col]
                original = _apply(self.u[:, : len(y)], y)
                r = self.b - (self.k @ original - shift * (self.m @ original))
                result = self._check(shift, original, r, rtol, len(y))
            if not result.converged and result.dimension < self._limit:
                # Inexact inverse or accumulated Arnoldi error. Keep true checks.
                yield self.solve(shift, rtol=rtol)
            else:
                yield result
