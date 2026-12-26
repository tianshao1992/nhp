"""cuDSS 的一次分解、多种右端 / One SPD factor for block and vector solves."""

from contextlib import ExitStack, contextmanager

import numpy as np


@contextmanager
def factor(k, width):
    """Use a sorted real float64 CSR matrix and one reusable column-major workspace.

    nvmath 1.1 高层接口固定右端形状。The public bindings can change dense
    descriptors between solves without changing the sparse factorization.
    """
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
        for phase in (lib.Phase.ANALYSIS, lib.Phase.FACTORIZATION):
            lib.execute(handle, phase, config, data, a, *blocks[width])
        info = np.empty(1, dtype=lib.get_data_param_dtype(lib.DataParam.INFO))
        written = np.zeros(1, dtype=np.uintp)

        def check(stage):
            # INFO 与 API 返回码独立。Read device status only after synchronizing the stream.
            lib.data_get(
                handle, data, lib.DataParam.INFO, info.ctypes.data, info.nbytes, written.ctypes.data
            )
            if written[0] != info.nbytes or info[0] != 0:
                raise ArithmeticError(f"cuDSS SPD {stage} failed (info={info[0]})")

        stream.synchronize()
        check("factorization")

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

        yield solve
