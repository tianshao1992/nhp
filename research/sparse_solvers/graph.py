"""将一步 Jacobi PCG 捕获为 CUDA Graph / One graph launch per Krylov step."""

from contextlib import contextmanager

import numpy as np


@contextmanager
def graph_solver(a):
    """Capture a fixed SPD operator. Reuse buffers and check convergence every step."""
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix

    # CuPy 14 cannot capture its cuSPARSE wrapper. One thread owns one CSR row.
    mv = cp.ElementwiseKernel(
        "raw int32 row, raw int32 col, raw float64 value, raw float64 p",
        "float64 q",
        """
        double s=0.;
        for(int j=row[i];j<row[i+1];++j) s+=value[j]*p[col[j]];
        q=s;
        """,
        "pcg_row",
    )
    dot = cp.ReductionKernel(
        "float64 x, float64 y", "float64 z", "x*y", "a+b", "z=a", "0", "pcg_dot"
    )
    if a.format != "csr" or not a.shape[0] or a.shape[0] != a.shape[1]:
        raise ValueError("Expected nonempty square CSR")
    if a.indices.dtype != np.int32 or a.indptr.dtype != np.int32 or a.dtype != np.float64:
        raise TypeError("CUDA Graph PCG requires float64 CSR and int32 indices")
    a.check_format(full_check=True)
    if not a.has_canonical_format or not np.all(a.diagonal() > 0):
        raise ValueError("Expected canonical SPD input")

    # Captured library workspace pointers must remain valid through the last replay.
    # 私有内存池隔离图内临时数组，防止被调用方重用。
    pool = cp.cuda.MemoryPool()
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, cp.cuda.using_allocator(pool.malloc):
        matrix = csr_matrix(a)
        inv = 1.0 / matrix.diagonal()
        n = len(inv)
        x, r, p, q, z = (cp.empty_like(inv) for _ in range(5))
        rho, err = (cp.empty((), dtype=a.dtype) for _ in range(2))

        def step():
            mv(matrix.indptr, matrix.indices, matrix.data, p, q)
            alpha = rho / dot(p, q)
            x[:] += alpha * p
            r[:] -= alpha * q
            dot(r, r, err)
            cp.multiply(inv, r, out=z)
            new = dot(r, z)
            p[:] = z + (new / rho) * p
            rho[...] = new

        def reset(b):
            x.fill(0)
            r.set(b, stream=stream)
            cp.multiply(inv, r, out=p)
            dot(r, p, rho)

        reset(np.ones(n))
        step()  # load kernels before capture
        stream.synchronize()
        stream.begin_capture()
        step()
        graph = stream.end_capture()

    def solve(b, rtol, maxiter):
        if graph is None:
            raise RuntimeError("The CUDA graph has been released")
        if np.shape(b) != (n,) or np.iscomplexobj(b) or not 0 < rtol < 1 or maxiter < 1:
            raise ValueError("Expected a real load, 0 < rtol < 1 and positive iteration limit")
        b = np.ascontiguousarray(b, dtype=np.float64)
        with stream:
            target = rtol**2 * (b @ b)
            if target == 0:
                return np.zeros_like(b), 0
            reset(b)
            for it in range(1, maxiter + 1):
                graph.launch(stream)
                if err.item() <= target:
                    break
            return x.get(), it

    try:
        yield solve
    finally:
        stream.synchronize()
        graph = None
