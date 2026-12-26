"""规则网格直接法 / Diagonalize the 3D Dirichlet stencil by orthonormal DST-I."""

from numbers import Real

import numpy as np
from scipy.fft import dstn

_BATCH = 1 << 20  # Target about 8 MiB of doubles per temporary, at least one slice.


def _odd_dst(x, xp):
    """In-place DST-I via batched real FFT. 每次只在一个方向做奇延拓。"""
    for axis in range(3):
        lines = xp.moveaxis(x, axis, -1)
        if lines.shape[0] < lines.shape[1]:
            lines = lines.swapaxes(0, 1)
        rows, width, n = lines.shape
        length = 2 * (n + 1)
        batch = max(1, _BATCH // (width * length))
        for start in range(0, rows, batch):
            v = lines[start : start + batch]
            # [0, v₁, …, vₙ, 0, −vₙ, …, −v₁] gives −2i times the sine sum.
            pad = xp.zeros((*v.shape[:2], length), dtype=x.dtype)
            pad[..., 1 : n + 1] = v
            xp.negative(v[..., ::-1], out=pad[..., n + 2 :])
            y = xp.fft.rfft(pad, axis=-1)
            xp.multiply(y.imag[..., 1 : n + 1], -1 / np.sqrt(length), out=v)


def box_solve(b, *, shift=0.0, cuda=False):
    """Solve (6 + shift) xᵢ − Σⱼ xⱼ = bᵢ over the six axis neighbours.

    仅限单位步长、边界为零的三维七点模板。b 存放内部节点的实数载荷。
    Return a host float64 array with the input shape. Each 1D eigenvalue
    is 4 sin²(π k / (2(n+1))), k=1…n. The shifted operator must be SPD.
    """
    b = np.asarray(b)
    if b.ndim != 3 or not b.size or b.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty 3D array of real loads")
    b = np.asarray(b, dtype=np.float64)
    if not np.isfinite(b).all() or not isinstance(shift, Real) or not np.isfinite(shift):
        raise ValueError("Expected finite loads and a finite real shift")
    shift = float(shift)
    eigen = [4 * np.sin(np.pi * np.arange(1, n + 1) / (2 * (n + 1))) ** 2 for n in b.shape]
    if sum(v[0] for v in eigen) + shift <= 0:
        raise ValueError("Shifted Dirichlet operator must be positive definite")

    if cuda:
        import cupy as xp

        x = xp.asarray(b, order="C")
        _odd_dst(x, xp)
    else:
        xp = np
        x = dstn(b, type=1, norm="ortho")

    # In the sine basis, A is diagonal. 分块计算分母，不组装三维刚度矩阵。
    lx, ly, lz = map(xp.asarray, eigen)
    batch = max(1, _BATCH // (len(ly) * len(lz)))
    for start in range(0, len(lx), batch):
        s = slice(start, start + batch)
        x[s] /= lx[s, None, None] + ly[None, :, None] + lz[None, None, :] + shift

    if cuda:
        _odd_dst(x, xp)
        return x.get()
    return dstn(x, type=1, norm="ortho", overwrite_x=True)
