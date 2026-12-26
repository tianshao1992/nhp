"""节点块 Jacobi / Local inverses for PCG and the finest elastic V-cycle."""

import numpy as np


def _damping(graph, linv, batch=1 << 16):
    """For Hᵢⱼ = Lᵢ⁻¹ Aᵢⱼ Lⱼ⁻ᵀ, bound each block row by 1 + Σⱼ≠ᵢ ‖Hᵢⱼ‖F."""
    # Reuse the canonical 3×3 BSR from aggregation. Bound temporary edge arrays.
    ptr = graph.indptr
    weight = np.zeros(len(linv))
    for start in range(0, len(graph.indices), batch):
        stop = min(start + batch, len(graph.indices))
        # Split batches may touch the same node. Accumulate once per block row.
        first, last = np.searchsorted(ptr, [start, stop - 1], side="right") - 1
        offsets = np.clip(ptr[first : last + 2], start, stop)
        rows = np.repeat(np.arange(first, last + 1), np.diff(offsets))
        cols = graph.indices[start:stop]
        h = linv[rows] @ graph.data[start:stop] @ linv[cols].transpose(0, 2, 1)
        size = np.sqrt(np.einsum("ijk,ijk->i", h, h))
        size[rows == cols] = 1.0
        weight[first : last + 1] += np.add.reduceat(size, offsets[:-1] - start)
    return (4 / 3) / weight


def nodal_jacobi(a, diagonal, xp, *, graph=None):
    """When given the AMG graph, damp each inverse for paired smoothing. 仅首层阻尼。"""
    if len(diagonal) % 3:
        raise ValueError("nodal3 requires complete xyz triples")
    blocks = np.empty((len(diagonal) // 3, 3, 3))
    blocks[:, range(3), range(3)] = diagonal.reshape(-1, 3)
    adjacent = a.diagonal(1)
    blocks[:, 0, 1] = blocks[:, 1, 0] = adjacent[::3]
    blocks[:, 1, 2] = blocks[:, 2, 1] = adjacent[1::3]
    blocks[:, 0, 2] = blocks[:, 2, 0] = a.diagonal(2)[::3]
    # Factor in batches. Keep exactly one 3×3 inverse per node on the device.
    for start in range(0, len(blocks), 1 << 16):
        local = blocks[start : start + (1 << 16)]
        local[:] = np.linalg.inv(np.linalg.cholesky(local))
    damping = _damping(graph, blocks) if graph is not None else None
    for start in range(0, len(blocks), 1 << 16):
        local = blocks[start : start + (1 << 16)]
        local[:] = local.transpose(0, 2, 1) @ local
    if damping is not None:
        blocks *= damping[:, None, None]
    inverse = xp.asarray(blocks)

    def apply(r):
        return (inverse @ r.reshape(len(inverse), 3, -1)).reshape(r.shape)

    return apply
