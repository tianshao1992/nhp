"""实稀疏平衡复核 / Recover products lost to cancellation in b − A x."""

from itertools import chain
from math import frexp, fsum, ldexp

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse

from .._roundoff import _product, _split


def _column_norms(v):
    """BLAS nrm2 scales each real vector before squaring. Check ratios at the caller."""
    if v.ndim == 1:
        return norm(v, check_finite=False)
    return np.array([norm(col, check_finite=False) for col in v.T])


def _batch_stop(ptr, start, limit=65536):
    """Exclusive end row for a CSR batch, including at least one complete row."""
    # An untyped Python int can make NumPy widen the whole int32 pointer
    # array for each search. Add in Python and check the end before casting.
    target = int(ptr[start]) + limit
    if target >= int(ptr[-1]):
        return len(ptr) - 1
    stop = int(ptr.searchsorted(ptr.dtype.type(target), side="right")) - 1
    return max(start + 1, stop)


def _column(a, x, b, correction=None):
    out = np.empty_like(b)
    ptr = a.indptr
    start = 0
    while start < len(b):
        # End on a complete row. A single wide row may exceed the batch size.
        first = int(ptr[start])
        stop = _batch_stop(ptr, start)
        entries = slice(first, ptr[stop])
        u, v = a.data[entries], x[a.indices[entries]]
        p, low = _product(u, v)
        extra = () if correction is None else _product(u, correction[a.indices[entries]])
        for i in range(start, stop):
            row = slice(ptr[i] - first, ptr[i + 1] - first)
            # Include b before rounding the sum. 先将 Ax 舍入再减 b 会丢掉小残差。
            terms = chain((-b[i],), p[row], low[row])
            if extra:
                terms = chain(terms, extra[0][row], extra[1][row])
            out[i] = -fsum(terms)
        start = stop
    return out


def _action_error(a, x):
    """Columnwise rounding allowance for a real CSR action, including a few sums."""
    # The magnitude sum also incurs rounding. Use eps rather than eps/2
    # and keep slack for scaling, subtraction and normal-range norm evaluation.
    weight = (np.diff(a.indptr) + 8.0) * np.finfo(float).eps
    magnitude = abs(a) @ abs(x)
    return _column_norms(magnitude * (weight if x.ndim == 1 else weight[:, None]))


def _sum_actions(b, *terms):
    """Accumulate b + sum(alpha * A @ x) before rounding. Real CSR and real vectors."""
    out = np.empty_like(b, dtype=float)
    start = 0
    with np.errstate(over="raise", invalid="raise"):
        while start < len(b):
            stop = min(_batch_stop(a.indptr, start) for _, a, _ in terms)
            parts = []
            for alpha, a, x in terms:
                if not alpha:
                    continue
                ptr = a.indptr[start : stop + 1]
                entries = slice(ptr[0], ptr[-1])
                u, v = a.data[entries], x[a.indices[entries]]
                factors = (alpha * v,) if abs(alpha) == 1 else _product(alpha, v)
                products = tuple(chain.from_iterable(_product(u, t) for t in factors))
                parts.append((ptr - ptr[0], products))
            for i in range(stop - start):
                row = (v[ptr[i] : ptr[i + 1]] for ptr, values in parts for v in values)
                out[start + i] = fsum(chain((b[start + i],), *row))
            start = stop
    return out


def _complex_terms(a, x, rows, shift=None):
    """Real and imaginary product expansions for -Ax or A(σx) on a CSR row batch."""
    ptr = a.indptr[rows.start : rows.stop + 1]
    entries = slice(ptr[0], ptr[-1])
    data = a.data[entries]
    v = x[a.indices[entries]]
    if shift is None:
        re, im = (-v.real,), (-v.imag,)
    else:
        # Do not round σx or assemble K - σM before summation.
        vr, vi = _split(v.real), _split(v.imag)
        re = (*_product(shift.real, v.real, right=vr), *_product(-shift.imag, v.imag, right=vi))
        im = (*_product(shift.real, v.imag, right=vi), *_product(shift.imag, v.real, right=vr))
        del vr, vi, v
    # Each stored entry multiplies two or eight parts on this same CSR slice.
    # Share the split only within the slice, never between matrices or sweeps.
    ar = data.real.astype(float, copy=False)
    parts = _split(ar)
    real = [_product(ar, part, left=parts) for part in re]
    imag = [_product(ar, part, left=parts) for part in im]
    if np.iscomplexobj(data):
        ai = data.imag.astype(float, copy=False)
        parts = _split(ai)
        real.extend(_product(ai, -part, left=parts) for part in im)
        imag.extend(_product(ai, part, left=parts) for part in re)
    return ptr - ptr[0], tuple(chain(*real)), tuple(chain(*imag))


def _grid_sum(b, kp, kr, mp, mr):
    """Sum the leading bits exactly across CSR rows, then add the small parts."""
    width = 1 + int(np.max(np.diff(kp) * len(kr) + np.diff(mp) * len(mr)))
    k_bounds = [float(np.abs(v).max(initial=0)) for v in kr]
    m_bounds = [float(np.abs(v).max(initial=0)) for v in mr]
    largest = max(float(np.abs(b).max(initial=0)), *k_bounds, *m_bounds)
    if not largest:
        return np.zeros_like(b), 0.0
    exponent = frexp(largest)[1] + width.bit_length()
    if not -960 <= exponent <= 1022:
        raise ArithmeticError("Unsafe extraction scale")

    # Adding offset rounds to a common grid with spacing 2^(exponent-52).
    # Both signs stay in one binade. Even the sum of the absolute grid
    # coefficients fits in 53 bits. Subtraction recovers each tail exactly.
    offset = ldexp(1.5, exponent)
    half_grid = ldexp(1.0, exponent - 53)
    high = (offset + b) - offset
    low = b - high
    for ptr, terms, bounds in ((kp, kr, k_bounds), (mp, mr, m_bounds)):
        if not ptr[-1]:
            continue
        rows = np.flatnonzero(np.diff(ptr))
        starts = ptr[rows]
        for v, bound in zip(terms, bounds, strict=True):
            # Below half a grid unit the extracted head is identically zero.
            # Keep the tail in its original position, including empty CSR rows.
            if bound < half_grid:
                if bound:
                    low[rows] += np.add.reduceat(v, starts)
                continue
            head = (offset + v) - offset
            high[rows] += np.add.reduceat(head, starts)
            low[rows] += np.add.reduceat(v - head, starts)

    # At most width terms per row, each tail <= eps * offset. Allow
    # for the within-array and between-array sums. Check final rounding
    # separately at the norm scale, including the load normalization.
    return high + low, 4 * width**2 * np.finfo(float).eps ** 2 * offset


def _pencil_batches(k, m, shift, x, b, *, segmented):
    out = np.empty_like(b, dtype=complex)
    start, error = 0, 0.0
    limit = 65536 if segmented else 8192
    while start < len(b):
        # One exceptionally wide row can exceed the batch target.
        stop = min(_batch_stop(p, start, limit) for p in (k.indptr, m.indptr))
        rows = slice(start, stop)
        kp, kr, ki = _complex_terms(k, x, rows)
        mp, mr, mi = _complex_terms(m, x, rows, shift)
        if segmented:
            out.real[rows], er = _grid_sum(b.real[rows], kp, kr, mp, mr)
            out.imag[rows], ei = _grid_sum(b.imag[rows], kp, ki, mp, mi)
            error = np.hypot(error, np.hypot(er, ei) * np.sqrt(rows.stop - start))
        else:
            for i in range(rows.stop - start):
                a, z = slice(kp[i], kp[i + 1]), slice(mp[i], mp[i + 1])
                j = start + i
                out.real[j] = fsum(chain((b.real[j],), *(t[a] for t in kr), *(t[z] for t in mr)))
                out.imag[j] = fsum(chain((b.imag[j],), *(t[a] for t in ki), *(t[z] for t in mi)))
        start = rows.stop
    return out, error


def _pencil_residual(k, m, shift, x, b, *, target=None):
    """Evaluate b - Kx + M(σx). An optional absolute target enables fast screening."""
    with np.errstate(over="raise", invalid="raise"):
        if target is not None and len(b) >= 512:
            try:
                out, error = _pencil_batches(k, m, shift, x, b, segmented=True)
                size = norm(out)
                error += 16 * np.finfo(float).eps * max(size, target)
                if error < min(abs(size - target), 1e-3 * size):
                    return out
            except ArithmeticError:
                pass
        # Always use full summation for ambiguous decisions and correction steps.
        return _pencil_batches(k, m, shift, x, b, segmented=False)[0]


def _two_sum(a, b):
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def compensated_add(high, low, increment, increment_low=None):
    """Add an update without immediately discarding its small part.

    Pass both returned arrays into the next update or equilibrium check.
    Input components are finite float64 or complex128 vectors or column
    blocks, with matching shapes. The low components should be roundoff
    terms relative to their respective high components.
    """
    high, low, step = map(np.asarray, (high, low, increment))
    parts = (high, low, step)
    if increment_low is not None:
        increment_low = np.asarray(increment_low)
        parts += (increment_low,)
    if (
        high.ndim not in (1, 2)
        or not high.size
        or high.dtype not in (np.float64, np.complex128)
        or any(
            v.shape != high.shape or v.dtype != high.dtype or not np.isfinite(v).all()
            for v in parts
        )
    ):
        raise ValueError("Expected matching finite float64 or complex128 columns")
    with np.errstate(over="raise", invalid="raise"):
        lead, error = _two_sum(high, step)
        tail = low if increment_low is None else low + increment_low
        return _two_sum(lead, tail + error)


def accurate_residual(a, x, b, *, low=None):
    """Evaluate a real CSR residual b − A x with split products and accurate sums.

    For independent checks and defect correction, not inner Krylov products.
    When supplied, low is accumulated as b - A x - A low, avoiding a rounded
    sum of the two displacement components before the sparse action.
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
    if low is not None:
        low = np.asarray(low)
        if low.shape != x.shape or low.dtype != np.float64 or not np.isfinite(low).all():
            raise ValueError("Expected matching finite float64 low parts")
    with np.errstate(invalid="raise", over="raise"):
        if x.ndim == 1:
            r = _column(a, x, b, low)
        else:
            r = np.column_stack(
                [
                    _column(a, x[:, i], b[:, i], None if low is None else low[:, i])
                    for i in range(x.shape[1])
                ]
            )
    if not np.isfinite(r).all():
        raise ArithmeticError("Non-finite compensated residual")
    return r


def _roundoff_limits(a, scale):
    """Screen raw and Jacobi-scaled CSR sums using two reusable scalar factors.

    For z=max |x_j/scale_j|, sum_j |a_ij x_j| <= z sum_j |a_ij| scale_j.
    All callers have a stored positive diagonal, hence no empty rows.
    """
    ptr = a.indptr
    eps = np.finfo(float).eps
    bound = np.empty_like(scale)
    start = 0
    with np.errstate(over="ignore", under="ignore"):
        while start < len(scale):
            first = int(ptr[start])
            stop = _batch_stop(ptr, start)
            entries = slice(first, ptr[stop])
            weights = np.abs(a.data[entries]) * scale[a.indices[entries]]
            sums = np.add.reduceat(weights, ptr[start:stop] - first)
            width = np.diff(ptr[start : stop + 1])
            bound[start:stop] = (width + 1.0) * eps * sums
            start = stop
        return norm(bound, check_finite=False), norm(scale * bound, check_finite=False)


def _checked_residual(a, x, b, scale, raw_target, scaled_target, limits):
    """Replay a column if CSR roundoff could change either stopping decision."""
    if not x.any():
        return b.copy()

    def at_risk(u, v, raw, scaled):
        peak = np.max(abs(u / scale))
        if peak == 0:
            return False

        def close(size, target, factor):
            # Include final subtraction and guard the comparison near the boundary.
            risk = peak * factor + 8 * np.finfo(float).eps * size
            return not risk < min(target, abs(size - target))

        return close(norm(v, check_finite=False), raw, limits[0]) or close(
            norm(scale * v, check_finite=False), scaled, limits[1]
        )

    r = b - a @ x
    if x.ndim == 1:
        return accurate_residual(a, x, b) if at_risk(x, r, raw_target, scaled_target) else r
    for j, u in enumerate(x.T):
        if at_risk(u, r[:, j], raw_target[j], scaled_target[j]):
            r[:, j] = accurate_residual(a, u, b[:, j])
    return r
