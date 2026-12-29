"""oneMKL PARDISO / 复用矩阵分解或同一稀疏模式的符号分析。"""

import ctypes as ct
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from numbers import Integral
from pathlib import Path
from threading import get_ident

import numpy as np
from scipy.sparse import issparse, triu

from ._symmetry import symmetric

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


@dataclass(frozen=True)
class PardisoMemory:
    """Internal in-core estimates in oneMKL KB. 不包含调用者的矩阵和工作数组。"""

    analysis_kb: int
    retained_kb: int
    numerical_kb: int
    factor_nnz: int

    @property
    def peak_kb(self):
        return max(self.analysis_kb, self.retained_kb + self.numerical_kb)


def _check_threads(threads):
    if threads is not None and (
        isinstance(threads, bool)
        or not isinstance(threads, Integral)
        or not 1 <= threads <= _MAX_INT
    ):
        raise ValueError("threads must be a positive LP64 integer")


def pardiso_memory(k, threads=None):
    """Estimate SPD factor storage using only phase 11. No test of definiteness.

    Even with int32 input CSR, fill may exceed 2³¹ entries. Use the dedicated
    64-bit entry point with all its defaults (one-based CSR, no pardisoinit).
    符号分析自身也需要内存。估算不承诺后续分解可行。
    """
    with _factor(k, threads, varying=False, budget=0) as estimate:
        return estimate


def pardiso64(k, *, max_peak_kb, threads=None):
    """Yield solve(b) after checking in-core estimates, without repeating analysis.

    限额只约束 phase 11 返回的估计值，不能限制进程实际占用。矩阵为实对称正定。
    Use the wide integer ABI for factor fill. Input CSR still has int32 limits.
    """
    if isinstance(max_peak_kb, bool) or not isinstance(max_peak_kb, Integral) or max_peak_kb <= 0:
        raise ValueError("max_peak_kb must be a positive integer")
    return _factor(k, threads, varying=False, budget=max_peak_kb)


def factor(k, threads=None):
    """Yield solve(b) for real (n,) vectors or (n,w) blocks on the calling thread.

    输入完整 CSR，内部只存储上三角。Phase 12 analyzes and factors once,
    phase 33 reuses the factors, and phase −1 releases them on every exit.
    """
    return _factor(k, threads, varying=False)


def sequence(first, threads=None):
    """Yield solve(b) and solve.refactor(next_matrix) on the calling thread.

    Full CSR, either float64 SPD or complex128 general. Phase 11 analyzes once.
    Phase 22 factors the first matrix and each update. Keep explicit zeros at
    cancellations so the pattern stays fixed. Verify each frequency's residual.
    Perturbed complex pivots raise ArithmeticError. Rescale or factor separately.
    For a complex matrix, solve(b, trans="T") uses Aᵀ and "H" uses Aᴴ.
    Each call defaults to "N", including after a transposed solve or refactor.
    更新失败后须重新进入上下文，不允许用旧因子继续回代。
    """
    return _factor(first, threads, varying=True)


def _matrix(k, dtype):
    if not issparse(k) or k.format != "csr" or k.dtype != dtype:
        raise TypeError(f"Expected a full {dtype.__name__} CSR matrix")
    n = k.shape[0]
    if k.shape != (n, n) or not 0 < n <= _MAX_INT or k.nnz > _MAX_INT:
        raise ValueError("Expected a nonempty square matrix within LP64 limits")
    # check_format can prune storage and replace index arrays. Validate a
    # separate CSR object. Real canonical input only needs a new upper triangle.
    real = dtype == np.float64
    a = type(k)((k.data, k.indices, k.indptr), shape=k.shape, copy=not real)
    a.check_format(full_check=True)
    if not a.has_canonical_format:
        if real:
            a = a.copy()
        a.sum_duplicates()  # Sort and assemble before testing the physical matrix.
    if not np.isfinite(a.data).all():
        raise ValueError("Expected finite matrix values")
    if real:
        if np.any(a.diagonal() <= 0):
            raise ValueError("Expected a positive diagonal")
        if not symmetric(a):
            raise ValueError("Expected symmetric stiffness")
        a = triu(a, format="csr")
    # General Z(ω), including nonsymmetric damping, retains both triangles.
    if np.any(np.diff(a.indptr) == 0):
        raise ValueError("Empty matrix row")
    return a


class _Solve:
    def __init__(self, a, call):
        self._a = a
        self._call = call
        self._owner = get_ident()
        self._valid = True

    def _check(self):
        if self._owner is None:
            raise RuntimeError("The PARDISO factorization has been released")
        if self._owner != get_ident():
            raise RuntimeError("Use the PARDISO factor on its owning thread")
        if not self._valid:
            raise RuntimeError("PARDISO refactor failed, open a new sequence")

    def refactor(self, matrix):
        self._check()
        self._valid = False
        a = self._a
        other = _matrix(matrix, a.dtype.type)
        if not np.array_equal(other.indptr, a.indptr) or not np.array_equal(
            other.indices, a.indices
        ):
            raise ValueError("PARDISO requires the same CSR sparsity pattern")
        # Preserve the addresses used by phase 11 and by iterative refinement.
        a.data[:] = other.data
        self._call(22)
        self._valid = True

    def __call__(self, b, *, trans="N"):
        self._check()
        if trans not in ("N", "T", "H"):
            raise ValueError("Expected trans='N', 'T' or 'H'")
        n, dtype = self._a.shape[0], self._a.dtype
        b = np.asarray(b)
        if b.ndim not in (1, 2) or len(b) != n or not 1 <= b.size // n <= _MAX_INT:
            raise ValueError("Expected a vector or a nonempty block of right-hand sides")
        if b.dtype.kind not in ("iufc" if dtype == np.complex128 else "iuf"):
            raise ValueError("Incompatible right-hand side dtype")
        b = np.asfortranarray(b, dtype=dtype)
        if not np.isfinite(b).all():
            raise ValueError("Expected finite right-hand sides")
        x = self._call(33, b, trans=trans)
        if not np.isfinite(x).all():
            raise ArithmeticError("Non-finite PARDISO solution")
        return x


@contextmanager
def _factor(k, threads, *, varying, budget=None):
    _check_threads(threads)
    if "ILP64" in os.getenv("MKL_INTERFACE_LAYER", "").upper():
        raise ValueError("PARDISO requires oneMKL LP64")
    general = varying and np.iscomplexobj(k)
    kind = 13 if general else 2
    a = _matrix(k, np.complex128 if general else np.float64)
    n = a.shape[0]
    lib = _runtime(Path(os.getenv("MKL_RT", "")))
    pt = (ct.c_void_p * 64)()
    if budget is not None:
        # pardiso_64 has no matching pardisoinit. Use defaults and one-based indices.
        run, integer = lib.pardiso_64, ct.c_int64
        run.argtypes, run.restype = [ct.c_void_p] * 16, None
        ip = (integer * 64)()
        ip[17] = -1
        rows, cols = (np.add(v, 1, dtype=np.int64) for v in (a.indptr, a.indices))
    else:
        run, integer = lib.pardiso, ct.c_int
        # 已加载的运行库可能忽略环境设置。Allow room for 64-bit initialization
        # and reject that ABI before exposing any int32 CSR buffers to PARDISO.
        ip = (integer * 128)()
        ip[64] = -999
        lib.pardisoinit(pt, ct.byref(ct.c_int64(kind)), ip)
        if ip[64] != -999:
            raise RuntimeError("Loaded oneMKL runtime is not LP64")
        ip[34] = 1
        if general:
            # Avoid value-dependent matching when reusing analysis across Z(ω).
            ip[10] = ip[12] = 0
        rows, cols = (np.ascontiguousarray(v, dtype=np.int32) for v in (a.indptr, a.indices))
    perm = np.zeros(n, dtype=cols.dtype)
    dummy = np.zeros(n, dtype=a.dtype)

    def number(value):
        return ct.byref(integer(value))

    def call(phase, b=dummy, *, trans="N"):
        x = np.empty_like(b)
        error = integer()
        # iparm(12) in Fortran. For real SPD all three operators coincide.
        if general:
            ip[11] = {"N": 0, "T": 2, "H": 1}[trans]
        if threads is not None:
            previous = lib.MKL_Set_Num_Threads_Local(threads)
        try:
            run(
                pt,
                number(1),
                number(1),
                number(kind),
                number(phase),
                number(n),
                a.data.ctypes.data,
                rows.ctypes.data,
                cols.ctypes.data,
                perm.ctypes.data,
                number(b.size // n),
                ip,
                number(0),
                b.ctypes.data,
                x.ctypes.data,
                ct.byref(error),
            )
        finally:
            if general:
                ip[11] = 0
            if threads is not None:
                lib.MKL_Set_Num_Threads_Local(previous)
        if error.value:
            raise ArithmeticError(f"PARDISO phase {phase} failed (error={error.value})")
        # A finite x and error=0 are possible even for singular complex systems.
        if general and phase == 22 and ip[13]:
            raise ArithmeticError(f"PARDISO phase 22 perturbed {ip[13]} complex pivots")
        return x

    solve = _Solve(a, call)
    try:
        if varying or budget is not None:
            call(11)
            if budget is not None:
                if min(ip[14:17]) < 0 or ip[17] < n:
                    raise ArithmeticError("Invalid PARDISO_64 memory statistics")
                estimate = PardisoMemory(*ip[14:18])
                if budget == 0:
                    yield estimate
                    return
                if estimate.peak_kb > budget:
                    raise MemoryError(f"PARDISO estimate {estimate.peak_kb} KB exceeds {budget} KB")
            call(22)
            yield solve if varying else solve.__call__
        else:
            call(12)
            yield solve.__call__
    finally:
        solve._owner = None
        solve._a = solve._call = None
        call(-1)
