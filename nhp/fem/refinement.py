"""Uniform C3D8 subdivision / 只按拓扑共享节点，保留贴合但未连接的接触面。"""

from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix

from .assembly import _mesh

_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)


def refine_h8(x, cells, split, *, groups=None):
    """Return xyz, C3D8 connectivity and inherited node sets (zero-based).

    Each parent edge is divided into split parts in reference coordinates.
    Original nodes keep their IDs. A new node joins a set iff every corner
    with nonzero shape function belongs to that set. Use conforming H8 input.
    """
    if isinstance(split, bool) or not isinstance(split, Integral) or split < 1:
        raise ValueError("split must be a positive integer")
    x, cells = _mesh(x, cells, 8)
    n = int(split)
    # 分母统一为 n³。Shared edge/face nodes have identical integer weights
    # even when two neighbouring elements number a face in different orders.
    grid = np.indices((n + 1,) * 3).reshape(3, -1).T
    a = grid[:, None, :]
    shape = np.prod(np.where(_CORNERS, a, n - a), axis=2)
    local = [list(zip(np.flatnonzero(w), w[w > 0])) for w in shape]
    offsets = grid.reshape(n + 1, n + 1, n + 1, 3)[:-1, :-1, :-1].reshape(-1, 3)
    children = np.ravel_multi_index((offsets[:, None] + _CORNERS).T, (n + 1,) * 3).T
    ids = {((i, n**3),): i for i in range(len(x))}
    fine = np.empty((len(cells), n**3, 8), dtype=np.int32)
    for parent, block in zip(cells, fine):
        nodes = []
        for support in local:
            key = tuple(sorted((parent[i], weight) for i, weight in support))
            nodes.append(ids.setdefault(key, len(ids)))
        block[:] = np.asarray(nodes)[children]

    # One sparse interpolation for geometry and all boundary labels.
    indptr = np.cumsum([0, *map(len, ids)])
    columns, weights = np.array([pair for key in ids for pair in key]).T
    interpolation = csr_matrix((weights / n**3, columns, indptr), shape=(len(ids), len(x)))
    labels = {}
    for name, indices in (groups or {}).items():
        indices = np.asarray(indices)
        if indices.ndim != 1 or (
            indices.size
            and (indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(x))
        ):
            raise ValueError(f"Invalid node set {name}")
        outside = np.ones(len(x))
        outside[indices.astype(int)] = 0
        labels[name] = np.flatnonzero(interpolation @ outside == 0)
    return interpolation @ x, fine.reshape(-1, 8), labels
