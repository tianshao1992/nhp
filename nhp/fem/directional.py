"""互易端口柔度的方向校正 / Low-rank updates of complex symmetric receptances."""

import numpy as np


def directional_receptance(estimate, loads, action, *, rtol=1e-12):
    """Correct an approximate G on span(loads), returning G_new and the number of RHS.

    action(U) evaluates the *actual* port displacements under columns of U.
    Assumes reciprocity Gᵀ = G (not Gᴴ = G). Other directions remain approximate.
    适用实端口和复对称动刚度。含陀螺项等非互易结构需另行处理。
    """
    g, loads = np.asarray(estimate), np.asarray(loads)
    if (
        g.ndim != 2
        or g.shape[0] != g.shape[1]
        or loads.ndim != 2
        or loads.shape[0] != g.shape[0]
        or not loads.size
        or not np.isfinite(g).all()
        or not np.isfinite(loads).all()
        or not 0 < rtol < 1
    ):
        raise ValueError("Need a finite square estimate and load columns, with 0 < rtol < 1")
    if np.max(abs(g - g.T)) > 1e-8 * np.max(abs(g)):
        raise ValueError("Expected a reciprocal estimate")
    g = 0.5 * (g + g.T)
    # 各列可有不同量纲 / Retain independent load directions regardless of column units.
    scales = np.max(abs(loads), axis=0)
    u, s, _ = np.linalg.svd(loads / np.where(scales, scales, 1), full_matrices=False)
    u = u[:, s > rtol * s[0]]
    if not u.size:
        return g, 0

    a = np.asarray(action(u))
    if a.shape != u.shape or not np.isfinite(a).all():
        raise ValueError("Port action must preserve the block shape and be finite")
    projected = u.T @ a
    if np.max(abs(projected - projected.T)) > 1e-8 * np.max(abs(a)):
        raise ValueError("Nonreciprocal port action on supplied directions")

    # ΔU = Y, Δᵀ = Δ, rank(Δ) ≤ 2 rank(U). Symmetrize only roundoff in UᵀY.
    y = a - g @ u
    cross = u.T @ y
    update = y @ u.conj().T
    return g + update + update.T - u.conj() @ (0.5 * (cross + cross.T)) @ u.conj().T, u.shape[1]
