"""cuDSS 实正定分解 / Reuse factors or symbolic analysis across real SPD solves."""

from contextlib import ExitStack, contextmanager
from numbers import Integral
from threading import get_ident

import numpy as np
from scipy.sparse import csr_array, issparse

from ._symmetry import symmetric


def _matrix(k):
    if not issparse(k) or k.format != "csr" or k.dtype != np.float64:
        raise TypeError("Expected a full float64 CSR matrix")
    if k.ndim != 2 or not k.shape[0] or k.shape[0] != k.shape[1]:
        raise ValueError("Expected a nonempty square matrix")
    # Do not trust cached flags or retain a view of the caller's pattern.
    a = csr_array((k.data, k.indices, k.indptr), shape=k.shape, copy=True)
    a.check_format(full_check=True)
    a.sum_duplicates()  # Keep explicit zeros when a coupling vanishes.
    if not np.isfinite(a.data).all() or np.any(a.diagonal() <= 0) or not symmetric(a):
        raise ValueError("Expected finite symmetric stiffness and positive diagonal")
    return a


class _Sequence:
    """Lifetime and input checks for a single analyzed CSR pattern."""

    def __init__(self, a, width, solve, update, device):
        self._a, self._width = a, width
        self._solve, self._update = solve, update
        self._owner, self._device = get_ident(), device
        self._ordinal = device()
        self._valid = True

    def _close(self):
        self._a = self._solve = self._update = self._owner = None

    def _check(self):
        if self._owner is None:
            raise RuntimeError("The cuDSS factorization has been released")
        if self._owner != get_ident() or self._device() != self._ordinal:
            raise RuntimeError("Use cuDSS on its owning thread and device")
        if not self._valid:
            raise RuntimeError("cuDSS update or solve failed, open a new sequence")

    def refactor(self, matrix):
        self._check()
        self._valid = False
        a, other = self._a, _matrix(matrix)
        if not np.array_equal(other.indptr, a.indptr) or not np.array_equal(
            other.indices, a.indices
        ):
            raise ValueError("cuDSS requires the same CSR sparsity pattern")
        self._update(other.data)
        self._valid = True

    def __call__(self, b):
        self._check()
        n = self._a.shape[0]
        b = np.asarray(b)
        if b.shape not in ((n,), (n, 1), (n, self._width)) or b.dtype.kind not in "iuf":
            raise ValueError("Expected a real vector, single column or full RHS block")
        b = np.asfortranarray(b, dtype=np.float64)
        if not np.isfinite(b).all():
            raise ValueError("Expected finite loads")
        self._valid = False
        x = self._solve(b)
        if not np.isfinite(x).all():
            raise ArithmeticError("Non-finite cuDSS solution")
        self._valid = True
        return x


def sequence(first, width=1):
    """Yield solve(b) and solve.refactor(matrix) for real SPD systems on one GPU.

    Supply full float64 host CSR matrices with the same assembled pattern, including
    explicit zeros. Use the opening thread and device. Host RHS shapes are (n,),
    (n, 1) or (n, width). Check each residual against its original matrix.
    更新失败须退出并重新进入上下文。符号分析、工作区和流在同一序列内复用。
    """
    if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
        raise ValueError("Expected a positive integer RHS width")
    return _factor(first, int(width), varying=True)


def factor(k, width):
    """Use a sorted real float64 CSR matrix and one reusable column-major workspace.

    nvmath 1.1 高层接口固定右端形状。The public bindings can change dense
    descriptors between solves without changing the sparse factorization.
    """
    return _factor(k, width, varying=False)


@contextmanager
def _factor(k, width, *, varying):
    if varying:
        k = _matrix(k)
    try:
        import cupy as cp
        from nvmath import CudaDataType as dtype
        from nvmath.bindings import cudss as lib
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("CUDA reduction requires CuPy, nvmath-python and cuDSS") from exc

    if k.dtype != np.float64 or k.format != "csr" or k.shape[0] != k.shape[1] or width < 1:
        raise ValueError("Expected a square float64 CSR matrix and a positive RHS width")
    if lib.get_property(0) != 1:
        raise RuntimeError("This solver requires cuDSS 1.x")
    n = k.shape[0]
    real = dtype.CUDA_R_64F
    index = {np.dtype("int32"): dtype.CUDA_R_32I, np.dtype("int64"): dtype.CUDA_R_64I}
    stream = cp.cuda.get_current_stream()
    # 描述符只借用地址。Keep all device arrays alive until the handles are released.
    offsets, columns, values = map(cp.asarray, (k.indptr, k.indices, k.data))
    rhs = cp.empty((n, width), dtype=np.float64, order="F")
    out = cp.empty_like(rhs)

    with ExitStack() as stack:
        handle = lib.create()
        stack.callback(lib.destroy, handle)
        lib.set_stream(handle, stream.ptr)
        config = lib.config_create()
        stack.callback(lib.config_destroy, config)
        data = lib.data_create(handle)
        stack.callback(lib.data_destroy, handle, data)
        a = lib.matrix_create_csr(
            n,
            n,
            k.nnz,
            offsets.data.ptr,
            0,
            columns.data.ptr,
            values.data.ptr,
            index[offsets.dtype],
            index[columns.dtype],
            real,
            lib.MatrixType.SPD,
            lib.MatrixViewType.FULL,
            lib.IndexBase.ZERO,
        )
        stack.callback(lib.matrix_destroy, a)

        def dense(array, count):
            desc = lib.matrix_create_dn(n, count, n, array.data.ptr, real, lib.Layout.COL_MAJOR)
            stack.callback(lib.matrix_destroy, desc)
            return desc

        # ARPACK 只用第一列。Both widths share storage on the same CUDA stream.
        blocks = {m: (dense(out, m), dense(rhs, m)) for m in {1, width}}
        stack.callback(blocks.clear)
        stack.callback(stream.synchronize)
        info = np.empty(1, dtype=lib.get_data_param_dtype(lib.DataParam.INFO))
        written = np.zeros(1, dtype=np.uintp)

        def check(stage):
            # INFO 与 API 返回码独立。Read device status only after synchronizing the stream.
            written.fill(0)
            lib.data_get(
                handle, data, lib.DataParam.INFO, info.ctypes.data, info.nbytes, written.ctypes.data
            )
            if written[0] != info.nbytes or info[0] != 0:
                raise ArithmeticError(f"cuDSS SPD {stage} failed (info={info[0]})")

        def numeric():
            lib.execute(handle, lib.Phase.FACTORIZATION, config, data, a, *blocks[width])
            stream.synchronize()
            check("factorization")

        lib.execute(handle, lib.Phase.ANALYSIS, config, data, a, *blocks[width])
        numeric()

        def solve(b):
            if not blocks:
                raise RuntimeError("The cuDSS factorization has been released")
            if b.shape not in ((n,), (n, 1), (n, width)):
                raise ValueError("Expected a vector or a full interface block")
            m = 1 if b.ndim == 1 else b.shape[1]
            rhs[:, :m].set(np.asfortranarray(b.reshape(n, m)), stream=stream)
            lib.execute(handle, lib.Phase.SOLVE, config, data, a, *blocks[m])
            result = out[:, :m].get(stream=stream, order="F")
            check("solve")
            return result.reshape(b.shape)

        if not varying:
            yield solve
            return

        def update(coefficients):
            # Keep all CSR device pointers fixed. Only numerical values change.
            values.set(coefficients, stream=stream)
            numeric()

        session = _Sequence(k, width, solve, update, cp.cuda.runtime.getDevice)
        try:
            yield session
        finally:
            session._close()
