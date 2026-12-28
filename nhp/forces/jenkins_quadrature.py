"""同一角度轨迹上的切线传播 / Gauss collocation of a scalar linear variation."""

import numpy as np
from numpy.polynomial import legendre

from .jenkins_reference import _NODES, _WEIGHTS, ReferenceError


def _integrals(nodes):
    """Integrate the Lagrange interpolant from −1 to every Gauss node."""
    degree = len(nodes) - 1
    v = legendre.legvander(nodes, degree)
    antiderivatives = legendre.legint(np.eye(len(nodes)), lbnd=-1)
    values = legendre.legvander(nodes, degree + 1) @ antiderivatives
    return np.linalg.solve(v.T, values.T).T


_PREFIX = _integrals(_NODES)


def refine(t, damping, limit=4.0):
    """Split only the panels with large Δt max|d|. Keep all original steps."""
    width = np.diff(t)
    decay = width * np.max(abs(damping.reshape(len(width), -1)), axis=1)
    if np.max(decay) <= limit:
        return t
    count = np.maximum(1, np.ceil(decay / limit))
    if not np.isfinite(count).all() or count.sum() > 100_000:
        raise ReferenceError("Unresolved stiff sliding panels")
    count = count.astype(int)
    index = np.repeat(np.arange(len(count)), count)
    offset = np.arange(len(index)) - (np.cumsum(count) - count)[index]
    extra = t[index] + width[index] * (offset / count[index])
    return np.r_[extra, t[-1]]


def collocate(half, damping, rhs, initial):
    """η′=−d η+r at consecutive Gauss nodes, for all columns of r in one solve.

    half is the vector of panel half-widths. Flatten the panel and Gauss axes
    of d and r in that order. Return η at the same nodes and at the final end.
    """
    shape = (len(half), len(_NODES))
    d = half[:, None] * damping.reshape(shape)
    if np.max(abs(d)) > 4:
        raise ReferenceError("Refine sliding panels before evaluating the tangent")
    r = half[:, None, None] * rhs.reshape(*shape, -1)
    # (I+h A diag(d)) Y = 1 η_in + h A r. Solve for the affine map on each step.
    matrix = np.eye(len(_NODES)) + _PREFIX * d[:, None, :]
    data = np.concatenate((np.ones((*shape, 1)), _PREFIX @ r), axis=2)
    stage = np.linalg.solve(matrix, data)
    if not np.isfinite(stage).all():
        raise ReferenceError("Unresolved sliding variation")
    gain, values = stage[:, :, :1], stage[:, :, 1:]
    eta = initial
    for j in range(len(half)):
        values[j] += gain[j] * eta
        eta = eta + _WEIGHTS @ (r[j] - d[j, :, None] * values[j])
    return values.reshape(rhs.shape), eta
