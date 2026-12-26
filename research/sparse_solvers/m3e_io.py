"""M³E Utemp20m / guenda11m. Stream row-sorted, one-based COO into host CSR."""

from operator import index

import numpy as np
from scipy.sparse import csr_matrix

_BLOCK = 1 << 18
# %12d %12d %20.12e\n. Decode entire fields at once, without Python row objects.
_RECORD = np.dtype(
    [("i", "S12"), ("s", "S1"), ("j", "S12"), ("t", "S1"), ("v", "S20"), ("end", "S1")]
)


def _check_symmetry(a):
    """Check local energy scaling and the overall norm without a full transpose.

    A coefficient near zero can result from cancellation. 用两端对角项归一化，
    避免微小系数自身作分母。同时防止超大对角项掩盖局部不对称。
    """
    root = np.sqrt(a.diagonal())
    error = size = 0.0
    for start in range(0, a.nnz, _BLOCK):
        end = min(start + _BLOCK, a.nnz)
        positions = np.arange(start, end, dtype=np.int32)
        rows = np.searchsorted(a.indptr, positions, side="right").astype(np.int32) - 1
        cols = a.indices[start:end]
        values = a.data[start:end]
        mirror = np.asarray(a[cols, rows]).ravel()
        delta = values - mirror
        if np.any(abs(delta) > 1e-12 * root[rows] * root[cols]):
            raise ValueError(f"Asymmetric M³E entries near record {start + 1}")
        # Count a missing or zero mirror twice, on the nonzero side only.
        delta[values == 0] = 0
        missing = delta[mirror == 0]
        error += delta @ delta + missing @ missing
        size += values @ values
    if not np.isfinite([error, size]).all() or error > 1e-24 * size:
        raise ValueError("Asymmetric M³E matrix in Frobenius norm")


def read_coo(stream, shape, *, progress=None):
    """Read a binary decompressed stream with header 'n nnz' and 47-byte records.

    shape = (n, nnz) from the catalogue. progress(done, nnz) runs after each
    block, before the symmetry check. Explicit zeros count toward the total.
    仅限按行、列严格升序的完整矩阵。正对角和对称性不保证正定。
    """
    n, nnz = map(index, shape)
    if tuple(map(int, stream.readline(128).split())) != (n, nnz):
        raise ValueError("M³E header disagrees with catalogue")
    if not 0 < n <= nnz <= min(n * n, np.iinfo(np.int32).max):
        raise ValueError("Invalid M³E dimensions for int32 CSR")
    ptr = np.empty(n + 1, dtype=np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.float64)
    previous_i = previous_j = np.int32(0)
    diagonal = 0
    for start in range(0, nnz, _BLOCK):
        stop = min(start + _BLOCK, nnz)
        size = (stop - start) * _RECORD.itemsize
        buf = stream.read(size)
        if len(buf) != size:
            raise ValueError(f"Truncated M³E stream near record {start + 1}")
        block = np.frombuffer(buf, dtype=_RECORD)
        if not ((block["s"] == b" ") & (block["t"] == b" ") & (block["end"] == b"\n")).all():
            raise ValueError(f"Expected 47-byte M³E records near record {start + 1}")
        i = block["i"].astype(np.int32)
        j, v = indices[start:stop], data[start:stop]
        j[:], v[:] = block["j"], block["v"]
        if min(i.min(), j.min()) < 1 or max(i.max(), j.max()) > n or not np.isfinite(v).all():
            raise ValueError("Invalid M³E index or coefficient")

        # A row may span two blocks. 只在行号增加时写入首项的偏移量。
        delta = np.diff(i, prepend=previous_i)
        if ((delta < 0) | (delta > 1)).any() or (
            (delta == 0) & (np.diff(j, prepend=previous_j) <= 0)
        ).any():
            raise ValueError("Expected consecutive rows with strictly increasing columns")
        first = np.flatnonzero(delta)
        ptr[i[first] - 1] = start + first
        diag = v[i == j]
        if (diag <= 0).any():
            raise ValueError("Expected positive diagonal")
        diagonal += len(diag)
        previous_i, previous_j = i[-1], j[-1]
        j -= 1
        if progress is not None:
            progress(stop, nnz)

    if stream.read(1) or diagonal != n:
        raise ValueError("Extra records or missing diagonal in M³E stream")
    ptr[n] = nnz
    a = csr_matrix((data, indices, ptr), shape=(n, n), copy=False)
    _check_symmetry(a)
    return a
