"""Rotor 67 面压力 / Centroid interpolation and consistent nodal forces for TD-45."""

from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from research.full_annulus import td45


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _weights(vertices):
    """重心坐标 / Project the origin onto each 3-D triangle plane."""
    a, b, c = np.moveaxis(vertices, -2, 0)
    normal = np.cross(b - a, c - a)
    area2 = _dot(normal, normal)
    scale = np.maximum(_dot(b - a, b - a), _dot(c - a, c - a))
    valid = area2 > 64 * np.finfo(float).eps * scale**2
    denominator = np.where(valid, area2, 1.0)
    i = _dot(np.cross(b, c), normal) / denominator
    j = _dot(np.cross(c, a), normal) / denominator
    weights = np.stack((i, j, 1 - i - j), axis=-1)
    return weights, valid & (weights.min(-1) >= -1e-10)


def interpolation(source, target, *, staged=True):
    """Sparse surface interpolator for MAP,,2,,1. Uncovered rows are zero.

    The vendor does not specify how overlapping candidate triangles are ranked.
    Use the smallest enclosing neighbour rank, then second largest, then nearest.
    """
    source, target = np.asarray(source), np.asarray(target)
    for points in (source, target):
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or points.dtype.kind not in "iuf"
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected finite real Cartesian points")
    count = min(20, len(source))
    if count < 3:
        raise ValueError("Need at least three pressure points")
    _, nearest = cKDTree(source).query(target, k=count)
    triangles = np.array(list(combinations(range(count), 3)))
    triangles = triangles[np.lexsort(triangles.T)]
    values = np.zeros((len(target), 3))
    columns = np.zeros_like(values, dtype=int)
    # 已找到包含三角形的行不再搜索 / Prune only after a complete rank prefix.
    begin = 0
    for limit in [5, 10, count] if staged and count > 10 else [count]:
        end = np.searchsorted(triangles[:, 2], limit)
        tri = triangles[begin:end]
        todo = np.flatnonzero(~values.any(axis=1))
        for start in range(0, len(todo), 64):
            rows = todo[start : start + 64]
            local = source[nearest[rows]] - target[rows, None].astype(float)
            weights, valid = _weights(local[:, tri])
            j = valid.argmax(1)
            ok = np.flatnonzero(valid.any(1))
            values[rows[ok]] = weights[ok, j[ok]]
            columns[rows[ok]] = nearest[rows[ok, None], tri[j[ok]]]
        begin = end
    matrix = sparse.csr_matrix(
        (values.ravel(), columns.ravel(), 3 * np.arange(len(target) + 1)),
        shape=(len(target), len(source)),
    )
    matrix.eliminate_zeros()
    return matrix


def panels(x, faces):
    """Q8 参考构形 / Return centres [m] and a face-to-DOF force map [m²]."""
    x, faces = np.asarray(x), np.asarray(faces)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or faces.ndim != 2
        or faces.shape[1] != 8
        or not len(faces)
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(x)
    ):
        raise ValueError("Expected Cartesian nodes and valid Q8 faces")
    xyz = x[faces]
    q, w = np.polynomial.legendre.leggauss(3)
    uv = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
    n, du, dv = td45.shape(uv)
    center = (n @ xyz)[:, 4]
    area = np.cross(du @ xyz, dv @ xyz) * np.outer(w, w).reshape(-1, 1)
    if np.any(_dot(area, area[:, 4, None]) <= 0):
        raise ValueError("Degenerate or folded Q8 face")
    # 单位正压力沿负法向 / −∫ Nᵀ (x_u × x_v) du dv, one column per face.
    forces = -(n.T @ area).reshape(len(faces), 24)
    dofs = 3 * faces[:, :, None].astype(int) + np.arange(3)
    matrix = sparse.csc_matrix(
        (forces.ravel(), dofs.ravel(), 24 * np.arange(len(faces) + 1)), shape=(x.size, len(faces))
    )
    return center, matrix
