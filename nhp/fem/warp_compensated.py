"""Two-part CSR actions for checking high-cancellation physical coordinates.

Optional Warp implementation. A real matrix stays on the chosen device.
The host API transfers both parts. The device API reuses caller buffers.
"""

import numpy as np
import warp as wp
from scipy.sparse import issparse

# TwoSum needs individual, correctly rounded operations. Only the product
# remainder below should be fused. Do not change unrelated Warp modules.
wp.set_module_options({"fast_math": False, "fuse_fp": False})


@wp.func_native("return fma(a, b, -p);")
def _remainder(a: wp.float64, b: wp.float64, p: wp.float64) -> wp.float64: ...


@wp.func
def _error(a: wp.float64, b: wp.float64, total: wp.float64):
    t = total - a
    return (a - (total - t)) + (b - t)


@wp.kernel(enable_backward=False)
def _apply(
    ptr: wp.array(dtype=wp.int32),
    col: wp.array(dtype=wp.int32),
    value: wp.array(dtype=wp.float64),
    x: wp.array2d(dtype=wp.float64),
    low: wp.array2d(dtype=wp.float64),
    out: wp.array2d(dtype=wp.float64),
    err: wp.array2d(dtype=wp.float64),
):
    i, k = wp.tid()
    head = wp.float64(0.0)
    tail = wp.float64(0.0)
    for j in range(ptr[i], ptr[i + 1]):
        m = col[j]
        a = value[j]
        b = x[m, k]
        p = a * b
        total = head + p
        tail += (_remainder(a, b, p) + a * low[m, k]) + _error(head, p, total)
        head = total
    result = head + tail
    out[i, k] = result
    err[i, k] = _error(head, tail, result)


class CompensatedCSR:
    """Apply a stored real CSR matrix to a two-part vector or column block.

    The operator owns a snapshot. Inputs are NumPy float64 or complex128.
    Real and imaginary parts are accumulated separately. Return two host
    arrays with the input dtype. Keep both arrays for subsequent operations.

    Uses FMA product remainders and a single accumulator of correction terms.
    Intended for finite normal-range arithmetic and nonoverlapping state
    components. Neither exact arithmetic nor a convergence certificate.
    Independently recompute the original residual for acceptance.
    """

    def __init__(self, a, *, device="cpu"):
        limit = np.iinfo(np.int32).max
        if (
            not issparse(a)
            or a.format != "csr"
            or a.ndim != 2
            or a.dtype != np.float64
            or min(a.shape) < 1
            or max(*a.shape, a.nnz) > limit
        ):
            raise ValueError("Expected a nonempty real float64 CSR matrix with 32-bit dimensions")
        a = a.copy()
        a.check_format(full_check=True)
        if not np.isfinite(a.data).all():
            raise ValueError("Expected finite matrix entries")
        self.device = wp.get_device(device)
        self.shape = a.shape
        self._empty = not a.nnz
        if not self._empty:
            self._ptr = wp.array(a.indptr.astype(np.int32), dtype=wp.int32, device=self.device)
            self._col = wp.array(a.indices.astype(np.int32), dtype=wp.int32, device=self.device)
            self._value = wp.array(a.data, dtype=wp.float64, device=self.device)

    def apply_device(self, x, low, out, tail):
        """Fill caller-owned Warp output arrays on this operator's device.

        All four arrays must be contiguous two-dimensional float64 buffers.
        Pass real and imaginary parts as separate columns. Read-only inputs
        may share storage. Both outputs must be disjoint from one another,
        the inputs and the matrix. No host copies, result allocation, or
        finite-value scans. Inputs and arithmetic must stay finite.

        On CUDA this enqueues work on the current stream. Keep the operator
        and buffers alive and order subsequent access on the same stream or
        synchronize explicitly. Check both parts before accepting a result.
        """
        buffers = (x, low, out, tail)
        for a in buffers:
            if (
                not isinstance(a, wp.array)
                or a.device != self.device
                or a.dtype != wp.float64
                or a.ndim != 2
                or not a.is_contiguous
                or not a.ptr
                or a.ptr % 8
            ):
                raise ValueError("Expected contiguous float64 matrices on the operator device")
        columns = x.shape[1]
        if (
            columns < 1
            or x.shape != (self.shape[1], columns)
            or low.shape != x.shape
            or out.shape != (self.shape[0], columns)
            or tail.shape != out.shape
        ):
            raise ValueError("Incompatible input and output shapes for the CSR action")

        def region(a, width):
            return a.ptr, a.ptr + a.size * width

        regions = [region(x, 8), region(low, 8)]
        if not self._empty:
            regions.extend((region(self._ptr, 4), region(self._col, 4), region(self._value, 8)))
        for a in (out, tail):
            start, end = region(a, 8)
            if any(start < right and left < end for left, right in regions):
                raise ValueError("Overlapping storage for a compensated CSR output")
            regions.append((start, end))

        if self._empty:
            out.zero_()
            tail.zero_()
            return
        wp.launch(
            _apply,
            dim=out.shape,
            inputs=[self._ptr, self._col, self._value, x, low],
            outputs=[out, tail],
            device=self.device,
        )

    def apply(self, x, low=None):
        """Return the high and low parts of A times (x + low), preserving vector rank."""
        x = np.asarray(x)
        if (
            x.dtype not in (np.float64, np.complex128)
            or x.ndim not in (1, 2)
            or not x.size
            or len(x) != self.shape[1]
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected compatible finite float64 or complex128 columns")
        low = np.zeros_like(x) if low is None else np.asarray(low)
        if low.shape != x.shape or low.dtype != x.dtype or not np.isfinite(low).all():
            raise ValueError("Expected matching finite low parts")
        shape = (self.shape[0], *x.shape[1:])
        if self._empty:
            return np.zeros(shape, x.dtype), np.zeros(shape, x.dtype)

        def pack(a):
            # Interleave real and imaginary columns. Flatten first to avoid
            # ambiguous strides on a single noncontiguous complex column.
            data = np.ascontiguousarray(a).ravel().view(np.float64).reshape(len(x), -1)
            return wp.array(data, dtype=wp.float64, device=self.device)

        def unpack(a):
            return a.numpy().view(x.dtype).reshape(shape).copy()

        u, v = pack(x), pack(low)
        grid = (self.shape[0], u.shape[1])
        head = wp.empty(grid, dtype=wp.float64, device=self.device)
        tail = wp.empty_like(head)
        self.apply_device(u, v, head, tail)
        h, t = unpack(head), unpack(tail)
        if not np.isfinite(h).all() or not np.isfinite(t).all():
            raise ArithmeticError("Non-finite compensated CSR action")
        return h, t
