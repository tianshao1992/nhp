"""等截面分层系统 / Cosine diagonalization of a uniform free-ended chain."""

from contextlib import nullcontext

import numpy as np
from scipy import sparse
from scipy.fft import dct, idct
from scipy.sparse.linalg import splu

from ._pardiso import sequence


def _factor(a, width, cuda, pardiso_threads, order):
    if cuda:
        from ._cudss import sequence as cudss

        return cudss(a, width)
    if pardiso_threads is not None:
        return sequence(a, threads=pardiso_threads)
    return nullcontext(splu(a.tocsc(), permc_spec=order).solve)


def solve_layers(a, coupling, loads, *, pardiso_threads=None, cuda=False, superlu_order=None):
    """Solve A xᵢ + D Σⱼ(xᵢ − xⱼ) = bᵢ over adjacent layers with insulated ends.

    A is a real SPD cross-section. D = diag(coupling) is nonnegative.
    loads and the returned field have shape (layers, n). No global assembly.
    Default SuperLU. Choose either oneMKL PARDISO via pardiso_threads or
    cuDSS via cuda=True. Only the sparse factors and solves run on the GPU.
    Both alternatives reuse symbolic analysis across cosine modes.
    With SuperLU, the default column ordering is MMD_AT_PLUS_A. To compare
    fill and time on a new mesh, try superlu_order="COLAMD" on the same inputs.
    仅适用于截面和层间耦合不随轴向变化的模型，首尾各只有一个邻层。
    """
    if not isinstance(cuda, (bool, np.bool_)):
        raise ValueError("Expected a boolean cuda flag")
    if cuda and pardiso_threads is not None:
        raise ValueError("Choose either cuda or pardiso_threads")
    if superlu_order is not None:
        if cuda or pardiso_threads is not None:
            raise ValueError("superlu_order only applies to the SuperLU backend")
        if not isinstance(superlu_order, str) or superlu_order not in (
            "NATURAL",
            "MMD_ATA",
            "MMD_AT_PLUS_A",
            "COLAMD",
        ):
            raise ValueError("Expected a valid SuperLU column ordering")
    order = superlu_order or "MMD_AT_PLUS_A"
    d, b = np.asarray(coupling), np.asarray(loads)
    if not sparse.issparse(a) or a.ndim != 2 or np.iscomplexobj(a):
        raise ValueError("Expected a real sparse cross-section")
    n = a.shape[0]
    if (
        not n
        or a.shape != (n, n)
        or d.shape != (n,)
        or b.ndim != 2
        or not len(b)
        or b.shape[1] != n
    ):
        raise ValueError("Expected a square section, one coupling per dof and a load per layer")
    if any(v.dtype.kind not in "fiu" or not np.isfinite(v).all() for v in (d, b)) or np.any(d < 0):
        raise ValueError("Expected finite real loads and nonnegative coupling")
    # Drop stored zeros once, so adding a diagonal cannot change the pattern.
    a = sparse.csr_matrix(a, dtype=float, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    if not np.isfinite(a.data).all() or np.any(a.diagonal() <= 0) or (a - a.T).nnz:
        raise ValueError("Expected a finite symmetric positive definite cross-section")

    # Independent layers share A. Uniform loads live in the constant mode even
    # with coupling. Avoid round-trip DCT leakage between very unequal loads.
    uniform = all(np.array_equal(row, b[0]) for row in b[1:])
    if uniform or not d.any():
        width = 1 if uniform else min(16, len(b))
        with _factor(a, width, cuda, pardiso_threads, order) as solve:
            if uniform:
                x = solve(np.asarray(b[0], dtype=float))
                return np.broadcast_to(x, b.shape).copy()
            # Limit temporary dense blocks to 16 layers, including a partial tail.
            out = np.empty(b.shape)
            for start in range(0, len(b), width):
                rows = slice(start, start + width)
                block = b[rows].T
                count = block.shape[1]
                if cuda and 1 < count < width:
                    # cuDSS has descriptors for one column and the full panel.
                    # Pad only the tail, never reopening the factorization.
                    padded = np.zeros((n, width), order="F")
                    padded[:, :count] = block
                    block = padded
                out[rows] = solve(np.asfortranarray(block, dtype=float))[:, :count].T
            return out

    # L = Qᵀ diag(λ) Q with Q the orthonormal DCT-II on cell centers.
    rhs = dct(b.astype(float, copy=False), axis=0, norm="ortho")
    eigenvalues = 4 * np.sin(np.arange(len(b)) * np.pi / (2 * len(b))) ** 2
    diagonal = sparse.diags(d, format="csr", dtype=np.float64)
    if not cuda and pardiso_threads is None:
        for j, lam in enumerate(eigenvalues):
            lu = splu((a + lam * diagonal).tocsc(), permc_spec=order)
            rhs[j] = lu.solve(rhs[j])
            del lu
    else:
        # No change in sparsity. Reuse ordering, keep only one numerical factor.
        with _factor(a, 1, cuda, pardiso_threads, order) as solve:
            for j, lam in enumerate(eigenvalues):
                if j:
                    solve.refactor(a + lam * diagonal)
                rhs[j] = solve(rhs[j])
    return idct(rhs, axis=0, norm="ortho", overwrite_x=True)
