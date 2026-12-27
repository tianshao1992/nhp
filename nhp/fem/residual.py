"""实稀疏平衡复核 / Recover products lost to cancellation in b − A x."""

from itertools import chain
from math import fsum

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse


def _column_norms(v):
    """BLAS nrm2 scales each real vector before squaring. Check ratios at the caller."""
    if v.ndim == 1:
        return norm(v, check_finite=False)
    return np.array([norm(col, check_finite=False) for col in v.T])


def _split(x):
    """Dekker split in binary64. 工作量按非零元数分批限制。"""
    c = (2**27 + 1) * x
    high = c - (c - x)
    return high, x - high


def _column(a, x, b):
    out = np.empty_like(b)
    ptr = a.indptr
    start = 0
    while start < len(b):
        # End on a complete row. A single wide row may exceed the batch size.
        first = int(ptr[start])
        stop = max(start + 1, int(np.searchsorted(ptr, first + 65536, side="right")) - 1)
        entries = slice(first, ptr[stop])
        u, v = a.data[entries], x[a.indices[entries]]
        p = u * v
        uh, ul = _split(u)
        vh, vl = _split(v)
        # TwoProduct: exact product = p + low in the normal exponent range.
        low = ul * vl - (((p - uh * vh) - ul * vh) - uh * vl)
        for i in range(start, stop):
            row = slice(ptr[i] - first, ptr[i + 1] - first)
            # Include b before rounding the sum. 先将 Ax 舍入再减 b 会丢掉小残差。
            out[i] = -fsum(chain((-b[i],), p[row], low[row]))
        start = stop
    return out


def accurate_residual(a, x, b):
    """Evaluate a real CSR residual b − A x with split products and accurate sums.

    For independent checks and defect correction, not inner Krylov products.
    双精度输入，适用于正常指数范围。不能恢复组装时已丢失的刚度项。
    """
    x, b = np.asarray(x), np.asarray(b)
    if not issparse(a) or a.format != "csr" or a.dtype.kind not in "fiu":
        raise ValueError("Expected a real CSR matrix")
    if (
        x.ndim not in (1, 2)
        or b.ndim != x.ndim
        or x.dtype.kind not in "fiu"
        or b.dtype.kind not in "fiu"
        or not x.size
        or a.shape != (len(b), len(x))
        or b.shape[1:] != x.shape[1:]
    ):
        raise ValueError("Expected compatible real vectors or column blocks")
    a = a.astype(float, copy=False)
    x, b = x.astype(float, copy=False), b.astype(float, copy=False)
    if not np.isfinite(x).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite displacement and load")
    with np.errstate(invalid="raise", over="raise"):
        if x.ndim == 1:
            r = _column(a, x, b)
        else:
            r = np.column_stack([_column(a, u, f) for u, f in zip(x.T, b.T, strict=True)])
    if not np.isfinite(r).all():
        raise ArithmeticError("Non-finite compensated residual")
    return r


def _checked_residual(a, x, b, scale, raw_target, scaled_target):
    """Check whether diagonal terms alone threaten either absolute target.

    This is a cancellation indicator, not a bound on the rounding error.
    仅在原方程复核或重启时使用，内部迭代仍用常规稀疏乘法。
    """
    if not x.any():
        return b.copy()

    def at_risk(u, raw, scaled):
        dx = u / scale  # √D x
        eps = np.finfo(float).eps
        return eps * norm(dx) >= scaled or eps * norm(dx / scale) >= raw

    if x.ndim == 1:
        if at_risk(x, raw_target, scaled_target):
            return accurate_residual(a, x, b)
        return b - a @ x

    # Keep the fast matrix-block multiply for ordinary columns.
    r = b - a @ x
    for j, u in enumerate(x.T):
        if at_risk(u, raw_target[j], scaled_target[j]):
            r[:, j] = accurate_residual(a, u, b[:, j])
    return r
