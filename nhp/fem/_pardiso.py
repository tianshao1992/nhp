"""oneMKL PARDISO / 用一次实对称正定分解求解多个右端。"""

import ctypes as ct
import os
from contextlib import contextmanager
from functools import cache
from numbers import Integral
from pathlib import Path
from threading import get_ident

import numpy as np
from scipy.sparse import issparse, triu

_MAX_INT = np.iinfo(np.int32).max


@cache
def _runtime(path):
    """Load one explicit LP64 runtime, leaving the process search path unchanged."""
    if not path.is_absolute() or not path.is_file():
        raise FileNotFoundError("Set MKL_RT to the absolute path of the oneMKL runtime")
    if os.name == "nt":
        # PyTorch may already own Intel OpenMP. Never load a second copy from MKL.
        omp = path.with_name("libiomp5md.dll")
        if omp.exists():
            kernel = ct.WinDLL("kernel32")
            kernel.GetModuleHandleW.restype = ct.c_void_p
            handle = kernel.GetModuleHandleW(omp.name)
            if handle:
                name = ct.create_unicode_buffer(32768)
                kernel.GetModuleFileNameW(ct.c_void_p(handle), name, len(name))
                if not omp.samefile(name.value):
                    raise RuntimeError("Use a oneMKL directory without a second OpenMP runtime")
    lib = ct.CDLL(str(path))
    lib.pardisoinit.argtypes = [ct.c_void_p] * 3
    lib.pardisoinit.restype = None
    lib.pardiso.argtypes = [ct.c_void_p] * 16
    lib.pardiso.restype = None
    lib.MKL_Set_Num_Threads_Local.argtypes = [ct.c_int]
    lib.MKL_Set_Num_Threads_Local.restype = ct.c_int
    return lib


def _int(value):
    return ct.byref(ct.c_int(value))


@contextmanager
def factor(k, threads=None):
    """Yield solve(b) for real (n,) vectors or (n,w) blocks on the calling thread.

    输入完整 CSR，内部只存储上三角。Phase 12 analyzes and factors once,
    phase 33 reuses the factors, and phase −1 releases them on every exit.
    """
    if threads is not None and (
        isinstance(threads, bool)
        or not isinstance(threads, Integral)
        or not 1 <= threads <= _MAX_INT
    ):
        raise ValueError("threads must be a positive LP64 integer")
    if "ILP64" in os.getenv("MKL_INTERFACE_LAYER", "").upper():
        raise ValueError("PARDISO requires oneMKL LP64")
    if not issparse(k) or k.format != "csr" or k.dtype != np.float64:
        raise TypeError("Expected a full real float64 CSR matrix")
    n = k.shape[0]
    if k.shape != (n, n) or not 0 < n <= _MAX_INT or k.nnz > _MAX_INT:
        raise ValueError("Expected a nonempty square matrix within LP64 limits")
    k.check_format(full_check=True)
    if not np.isfinite(k.data).all() or np.any(k.diagonal() <= 0):
        raise ValueError("Expected finite stiffness and a positive diagonal")
    if np.linalg.norm((k - k.T).data) > 1e-12 * np.linalg.norm(k.data):
        raise ValueError("Expected symmetric stiffness")
    a = triu(k, format="csr")
    a.sum_duplicates()
    a.sort_indices()
    rows, cols = (np.ascontiguousarray(v, dtype=np.int32) for v in (a.indptr, a.indices))
    perm = np.zeros(n, np.int32)
    lib = _runtime(Path(os.getenv("MKL_RT", "")))

    # 已加载的运行库可能忽略环境设置。Allow room for 64-bit initialization
    # and reject that ABI before exposing any int32 CSR buffers to PARDISO.
    pt = (ct.c_void_p * 64)()
    ip = (ct.c_int * 128)()
    ip[64] = -999
    lib.pardisoinit(pt, ct.byref(ct.c_int64(2)), ip)
    if ip[64] != -999:
        raise RuntimeError("Loaded oneMKL runtime is not LP64")
    ip[34] = 1  # zero-based CSR
    owner = get_ident()

    def call(phase, b):
        x = np.empty_like(b)
        error = ct.c_int()
        if threads is not None:
            previous = lib.MKL_Set_Num_Threads_Local(threads)
        try:
            lib.pardiso(
                pt,
                _int(1),
                _int(1),
                _int(2),
                _int(phase),
                _int(n),
                a.data.ctypes.data,
                rows.ctypes.data,
                cols.ctypes.data,
                perm.ctypes.data,
                _int(b.size // n),
                ip,
                _int(0),
                b.ctypes.data,
                x.ctypes.data,
                ct.byref(error),
            )
        finally:
            if threads is not None:
                lib.MKL_Set_Num_Threads_Local(previous)
        if error.value:
            raise ArithmeticError(f"PARDISO phase {phase} failed (error={error.value})")
        return x

    def solve(b):
        if owner is None:
            raise RuntimeError("The PARDISO factorization has been released")
        if owner != get_ident():
            raise RuntimeError("Use the PARDISO factor on its owning thread")
        b = np.asarray(b)
        if b.ndim not in (1, 2) or len(b) != n or not 1 <= b.size // n <= _MAX_INT:
            raise ValueError("Expected a vector or a nonempty block of right-hand sides")
        if b.dtype.kind not in "iuf" or not np.isfinite(b).all():
            raise ValueError("Expected finite real right-hand sides")
        x = call(33, np.asfortranarray(b, dtype=np.float64))
        if not np.isfinite(x).all():
            raise ArithmeticError("Non-finite PARDISO solution")
        return x

    dummy = np.zeros(n)
    try:
        call(12, dummy)
        yield solve
    finally:
        owner = None
        call(-1, dummy)
