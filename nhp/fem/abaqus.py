"""Abaqus/Standard *MATRIX OUTPUT 组装矩阵 / Assembled real operators only."""

from array import array
from math import isfinite
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, tril, triu

from .matrices import FEMatrices


def _entries(path, index):
    """逐行读取稀疏坐标 / Store triplets, sharing the label index across M, K and C."""
    rows, cols, values = array("q"), array("q"), array("d")
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            raw = raw.strip()
            if not raw or raw.startswith("**"):
                continue
            fields = raw.split(",") if "," in raw else raw.split()
            try:
                value = float(fields[-1].replace("D", "E").replace("d", "e"))
                if not isfinite(value):
                    raise ValueError("non-finite matrix entry")
                if index is None:
                    i, j = map(int, fields[:-1])
                    if min(i, j) < 1:
                        raise ValueError("equation numbers must start at 1")
                    i, j = i - 1, j - 1
                else:
                    a, u, b, v = map(int, fields[:-1])
                    if not a or not b or min(u, v) < 1:
                        raise ValueError("expected nonzero nodes and positive DOFs")
                    # 负编号表示内部节点 / Preserve negative internal node labels.
                    i = index.setdefault((a, u), len(index))
                    j = index.setdefault((b, v), len(index))
                rows.append(i)
                cols.append(j)
                values.append(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{path}:{line}: {error}") from error
    if not values:
        raise ValueError(f"{path}: empty matrix")
    return np.asarray(rows), np.asarray(cols), np.asarray(values)


def read_abaqus(
    mass, stiffness, damping=None, *, format="matrix-input", storage="full", dofs=None, size=None
):
    """Read MASS, STIF and optional viscous DMPV files from one matrix generation step.

    五列默认按 (节点, 自由度) 排序，三列按 1 起始的方程号排列。
    For coordinate files, give size or ordered dofs to retain trailing zero equations.
    Only select lower/upper for symmetric half storage in the selected DOF order.
    """
    if format not in ("matrix-input", "coordinate"):
        raise ValueError("format must be 'matrix-input' or 'coordinate'")
    if storage not in ("full", "lower", "upper"):
        raise ValueError("storage must be 'full', 'lower' or 'upper'")
    if size is not None and (not isinstance(size, Integral) or size < 1):
        raise ValueError("size must be a positive integer")
    labels = None if dofs is None else tuple((node, dof) for node, dof in dofs)
    index = {} if format == "matrix-input" else None
    paths = [mass, stiffness] if damping is None else [mass, stiffness, damping]
    entries = [_entries(path, index) for path in paths]

    # 共享坐标系。单个矩阵可能少行 / One operator may omit entire zero rows.
    if index is not None:
        if labels is None:
            labels = tuple(sorted(index))
        order = {key: i for i, key in enumerate(labels)}
        if not index.keys() <= order.keys():
            raise ValueError("dofs omits a node/DOF present in the matrix files")
        permutation = np.array([order[key] for key in index])
    if labels is not None:
        if size is not None and size != len(labels):
            raise ValueError("size must match the number of DOFs")
        size = len(labels)
    elif size is None:
        size = 1 + int(max(max(i.max(), j.max()) for i, j, _ in entries))

    def assemble(i, j, values):
        if index is not None:
            i, j = permutation[i], permutation[j]
        if (storage == "lower" and (i < j).any()) or (storage == "upper" and (i > j).any()):
            raise ValueError(f"entries outside the {storage} triangle")
        matrix = csr_matrix((values, (i, j)), shape=(size, size))
        if storage == "lower":
            return matrix + tril(matrix, -1).T
        if storage == "upper":
            return matrix + triu(matrix, 1).T
        return matrix

    return FEMatrices(
        M=assemble(*entries[0]),
        K=assemble(*entries[1]),
        C=assemble(*entries[2]) if damping is not None else None,
        dofs=labels,
    )
