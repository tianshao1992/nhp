"""分层初值与多起点搜索 / Seed design and full-state root clustering."""

from numbers import Integral

import numpy as np
import torch
from scipy.special import ndtri

from ..local import SolverError
from .deflation import DeflationPole


def stratified_starts(center, radius, count, *, seed, layers=3, weights=None):
    """Yield count Latin-hypercube samples per radial layer around center.

    每层前 1/3 保留等向扰动。With weights, divide the other directions
    componentwise by these positive factors before normalizing to unit length.
    """
    from scipy.stats import qmc

    center = np.asarray(center, dtype=float)
    if center.ndim != 1 or not center.size or not np.isfinite(center).all():
        raise ValueError("expected a nonempty finite center vector")
    if not 0 < radius < np.inf:
        raise ValueError("expected a finite positive radius")
    if not all(
        isinstance(n, Integral) and not isinstance(n, bool) and n > 0 for n in (count, layers)
    ):
        raise ValueError("count and layers must be positive integers")
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != center.shape or not np.all((weights > 0) & np.isfinite(weights)):
            raise ValueError("require one finite positive weight per coordinate")

    design = qmc.LatinHypercube(d=len(center) + 1, seed=seed)
    for layer in range(layers):
        samples = design.random(count)
        distances = (layer + samples[:, :1]) * (radius / layers)
        directions = ndtri(samples[:, 1:])
        if weights is not None:
            directions[count // 3 :] /= weights
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        yield from center + distances * directions


def multistart(starts, solve, *, rtol=1e-7, atol=0.0):
    """返回 (完整解, 命中次数) / Keep the first root and count matches in ‖·‖∞.

    solve(seed) must verify the original residual and return a tensor or NumPy
    vector. None, SolverError and DeflationPole reject a trial. Other errors
    propagate. Finite sampling does not certify that all roots were found.
    """
    if not 0 <= rtol < 1 or not 0 <= atol < np.inf:
        raise ValueError("require 0 ≤ rtol < 1 and finite atol ≥ 0")
    roots, vectors, hits = [], [], []
    for start in starts:
        try:
            q = solve(start)
        except (SolverError, DeflationPole):
            continue
        if q is None:
            continue
        x = q.detach().cpu().numpy() if torch.is_tensor(q) else np.asarray(q)
        x = x.ravel()
        if not x.size or not np.isfinite(x).all():
            raise ValueError("expected a finite, nonempty solution")
        for i, known in enumerate(vectors):
            if known.shape != x.shape:
                raise ValueError("inconsistent solution size")
            scale = max(abs(x).max(), abs(known).max())
            if abs(x - known).max() <= atol + rtol * scale:
                hits[i] += 1
                break
        else:
            roots.append(q)
            vectors.append(x)
            hits.append(1)
    return list(zip(roots, hits, strict=True))
