"""旋转周期结构 / Translational sector traces, contact jumps and cyclic assembly.

One Cartesian xyz triple per node. R maps coordinates from the neighboring
sector into the current one. The phase convention is q[j+1] = exp(−iφ) q[j].
"""

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def _rotation(matrix):
    r = np.asarray(matrix)
    if (
        r.shape != (3, 3)
        or r.dtype.kind not in "iuf"
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-8)
        or np.linalg.det(r) < 0
    ):
        raise ValueError("expected a proper 3D rotation")
    return r


def _pair(n, pair, *, matching=True):
    low, high = map(np.asarray, pair)
    for nodes in (low, high):
        if (
            nodes.ndim != 1
            or not nodes.size
            or nodes.dtype.kind not in "iu"
            or nodes.min() < 0
            or nodes.max() >= n
        ):
            raise ValueError("face indices must be integers in [0, n)")
    if matching and high.size != low.size:
        raise ValueError("paired faces require equally sized node lists")
    return low, high


def match(x, low, high, rotation):
    """旋转后寻找最近邻 / Inspect uniqueness and distances before tying nodes."""
    x = np.asarray(x)
    low, high = _pair(len(x), (low, high), matching=False)
    distance, indices = cKDTree(x[high]).query(x[low] @ _rotation(rotation).T)
    return high[indices], distance


def trace(n, fixed, pairs, rotation):
    """匹配切面 / u[j] = T0 q[j] + T1 q[j+1], after clamping fixed nodes."""
    low, high = map(np.concatenate, zip(*(_pair(n, pair) for pair in pairs)))
    fixed = np.asarray(fixed)
    if fixed.size and (fixed.dtype.kind not in "iu" or fixed.min() < 0 or fixed.max() >= n):
        raise ValueError("fixed indices must be integers in [0, n)")
    keep = ~np.isin(low, fixed)
    if not np.array_equal(keep, ~np.isin(high, fixed)):
        raise ValueError("clamp both members of each fixed pair")
    low, high = low[keep], high[keep]
    if np.unique(np.r_[low, high]).size != 2 * len(low):
        raise ValueError("active periodic pairs must be one-to-one and disjoint")
    free = np.setdiff1d(np.arange(n), np.r_[fixed, high])
    eye = sparse.eye(n, format="csr")
    t0 = sparse.kron(eye[:, free], np.eye(3), format="csr")
    links = eye[:, high] @ eye[low][:, free]
    return t0, sparse.kron(links, _rotation(rotation), format="csr")


def jump(n, pair, phase, rotation, frame):
    """相对位移 / B u = frame (u_high − exp(−iφ) R u_low). Apply Bᴴ to forces."""
    low, high = _pair(n, pair)
    frame = np.asarray(frame)
    if frame.ndim != 2 or frame.shape[1] != 3 or not np.isfinite(frame).all():
        raise ValueError("frame must contain local xyz directions")
    eye = sparse.eye(n, format="csr")
    return (
        sparse.kron(eye[high], frame)
        - np.exp(-1j * phase) * sparse.kron(eye[low], frame @ _rotation(rotation))
    ).tocsr()


def blocks(a, t0, t1):
    """单扇区贡献 / Diagonal and forward blocks of the periodic ring."""
    return t0.conj().T @ a @ t0 + t1.conj().T @ a @ t1, t0.conj().T @ a @ t1


def ring(diag, forward, sectors):
    """整盘坐标以各扇区局部轴表示 / Sparse annulus in sector-local axes."""
    shift = sparse.eye(sectors, format="csr")[np.roll(np.arange(sectors), -1)]
    off = sparse.kron(shift, forward, format="csr")
    return sparse.kron(sparse.eye(sectors), diag, format="csr") + off + off.conj().T


def cyclic(diag, forward, phase):
    """节径分块 / Hermitian matrix for q_{s+1} = exp(-i phase) q_s."""
    off = np.exp(-1j * phase) * forward
    return diag + off + off.conj().T
