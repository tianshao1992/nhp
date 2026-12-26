"""同位静柔度 / Variational checks for a few real collocated loads."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.sparse import issparse

from .block import _energy_basis
from .residual import accurate_residual


@dataclass(frozen=True)
class ComplianceBounds:
    stationary: np.ndarray
    gain: np.ndarray
    upper: np.ndarray | None
    rank: int

    @property
    def lower(self):
        return self.stationary + self.gain


def _columns(data, n):
    block = np.asarray(data)
    if (
        block.ndim not in (1, 2)
        or not block.size
        or len(block) != n
        or block.dtype.kind not in "fiu"
        or not np.isfinite(block).all()
    ):
        raise ValueError("Expected finite real vectors or column blocks")
    return block.astype(float, copy=False).reshape(n, -1)


def _symmetric(h):
    if not np.isfinite(h).all():
        raise ArithmeticError("Non-finite compliance, rescale the loads")
    return 0.5 * h + 0.5 * h.T


def compliance_bounds(a, loads, x, *, directions=None, eigenvalue_floor=None):
    """Bound Fᵀ A⁻¹ F in the PSD order for a real SPD CSR matrix.

    Supply one column per load and approximate displacement. Optional directions
    are a narrow host basis or a function of the n by p residual block. A known
    0 < eigenvalue_floor <= λ_min(A) gives an upper bound. The caller guarantees
    SPD and the floor. 精确算术下的二次型界，非逐元素或浮点区间保证。
    """
    if (
        not issparse(a)
        or a.ndim != 2
        or a.format != "csr"
        or not a.shape[0]
        or a.dtype.kind not in "fiu"
        or a.shape[0] != a.shape[1]
        or not np.isfinite(a.data).all()
        or (a != a.T).nnz
        or np.any(a.diagonal() <= 0)
    ):
        raise ValueError("Expected a real symmetric positive definite CSR matrix")
    alpha = eigenvalue_floor
    if alpha is not None and (
        isinstance(alpha, bool)
        or not isinstance(alpha, Real)
        or not np.isfinite(alpha)
        or not 0 < alpha <= a.diagonal().min()
    ):
        raise ValueError("Expected a positive finite lower bound on the smallest eigenvalue")
    n = a.shape[0]
    f, x = _columns(loads, n), _columns(x, n)
    if x.shape != f.shape:
        raise ValueError("Expected one displacement per load")
    with np.errstate(invalid="raise", over="raise", divide="raise"):
        r = accurate_residual(a, x, f)
        h = _symmetric(f.T @ x + x.T @ r)
        gain, rank, s = np.zeros_like(h), 0, r
        if directions is not None:
            z = _columns(directions(r.copy()) if callable(directions) else directions, n)
            size = np.max(abs(z), axis=0)
            keep = size > 0
            if keep.any():
                z = z[:, keep] / size[keep]
                az = -accurate_residual(a, z, np.zeros_like(z))
                gram = z.T @ az
                if np.any(gram.diagonal() <= 0):
                    raise ArithmeticError("Expected positive energy on nonzero directions")
                basis = z @ _energy_basis(gram)
                rank = basis.shape[1]
                y = basis @ (basis.T @ r)
                s = accurate_residual(a, y, r)
                # Recompute the work even for an inexact projection Y.
                # 二次余项始终为 Sᵀ A⁻¹ S，不能直接用预条件器代替 A⁻¹。
                gain = _symmetric(y.T @ r + s.T @ y)
        lower = h + gain
        upper = None
        if alpha is not None:
            # Scale before squaring to avoid losing small nonzero residuals.
            scaled = s / np.sqrt(alpha)
            upper = _symmetric(lower + scaled.T @ scaled)
    return ComplianceBounds(h, gain, upper, rank)
