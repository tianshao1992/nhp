"""多右端块 PCG / Shared block Krylov space for a real SPD matrix."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .pcg import PCG
from .residual import _checked_residual, _column_norms


@dataclass(frozen=True)
class BlockPCGResult:
    x: np.ndarray
    steps: int
    residual: np.ndarray
    scaled_residual: np.ndarray
    restarts: int
    converged: bool


def _host(a):
    return a if isinstance(a, np.ndarray) else a.get()


def _energy_basis(h):
    """Return C with Cᵀ H C = I on the independent energy directions."""
    d = h.diagonal()
    if not np.isfinite(h).all() or (d < 0).any():
        raise ArithmeticError("Energy Gram breakdown: check positive definiteness")
    scale = np.sqrt(np.where(d > 0, d, 1.0))
    h = h / scale[:, None] / scale
    w, v = np.linalg.eigh((h + h.T) * 0.5)
    cutoff = 1e-12 * w[-1]
    if w[-1] <= 0 or w[0] < -cutoff:
        raise ArithmeticError("Energy Gram breakdown: check matrix and directions")
    # 截断的是本步搜索方向，所有原始载荷仍各自保留残差。
    keep = w > cutoff
    return v[:, keep] / np.sqrt(w[keep]) / scale[:, None]


def _directions(solver, p):
    """Normalize P in the A inner product, removing only dependent directions."""
    q = solver.a @ p
    # Only the small energy Gram matrix moves to the CPU for rank detection.
    c = solver.xp.asarray(_energy_basis(_host(p.T @ q)))
    return p @ c, q @ c


def block_pcg(solver: PCG, b, *, rtol=1e-8, maxiter=1500):
    """Solve AX=B for a narrow host block, reusing a CPU or CUDA PCG instance.

    Each step mixes all loads. Both returned residuals are per-column ratios
    on the original host matrix. 零载荷返回零解，每列都达标才报告收敛。
    """
    b = np.asarray(b)
    if b.ndim != 2 or b.shape[0] != solver.host.shape[0] or not b.size:
        raise ValueError("Expected a nonempty n by m load block")
    if b.dtype.kind not in "iuf" or not np.isfinite(b).all():
        raise ValueError("Expected finite real loads")
    if (
        not 0 < rtol < 1
        or isinstance(maxiter, bool)
        or not isinstance(maxiter, Integral)
        or maxiter < 1
    ):
        raise ValueError("Expected 0 < rtol < 1 and a positive iteration limit")

    # 单独归一化载荷 / Keep weak RHS columns visible beside strong ones.
    b = np.asarray(b, dtype=float)
    amp = np.max(abs(b), axis=0)
    amp[amp == 0] = 1.0
    rhs = b / amp
    weight = solver.scale[:, None]
    nb, ns = _column_norms(rhs), _column_norms(weight * rhs)
    empty = nb == 0
    nb[empty] = ns[empty] = 1.0
    # If stiffness units push squared energies out of range, split the exponent
    # between the raw and weighted loads. Keep ordinary RHS normalization intact.
    bounds = np.finfo(float)
    risky = (rtol * ns < np.sqrt(bounds.tiny)) | (ns > np.sqrt(bounds.max))
    if risky.any():
        with np.errstate(over="ignore"):
            amp[risky] *= np.sqrt(ns[risky] / nb[risky])
        if not np.all((amp > 0) & np.isfinite(amp)):
            raise ArithmeticError("Rescale the load before solving")
        rhs = b / amp
        nb, ns = _column_norms(rhs), _column_norms(weight * rhs)
        nb[empty] = ns[empty] = 1.0
    xp = solver.xp
    target, scaled_target = xp.asarray(rtol * nb), xp.asarray(rtol * ns)
    t = solver.t
    u = xp.zeros(b.shape) if t is None else t @ (t.T @ xp.asarray(rhs))
    del rhs
    steps = restarts = 0
    unchanged = False
    while True:
        x = _host(u) * amp
        true = _checked_residual(
            solver.host, x, b, solver.scale, rtol * nb * amp, rtol * ns * amp, solver._roundoff
        )
        true /= amp
        raw = _column_norms(true) / nb
        scaled = _column_norms(weight * true) / ns
        if not np.isfinite([raw, scaled]).all():
            raise ArithmeticError("Non-finite true residual")
        active = (raw > rtol) | (scaled > rtol)
        if not active.any() or steps == maxiter or unchanged:
            return BlockPCGResult(x, steps, raw, scaled, restarts, not active.any())

        restarts += int(steps > 0)
        if restarts:
            # Accumulate the block correction before adding it to the previous iterate.
            base, u = u, xp.zeros_like(u)
            target = xp.asarray(np.minimum(rtol, 0.1 * raw) * nb)
            scaled_target = xp.asarray(np.minimum(rtol, 0.1 * scaled) * ns)
        true *= active
        r = xp.asarray(true)
        p = solver._precondition(r)
        while steps < maxiter:
            # PᵀAP = I, Q = AP.  The rectangular step includes dependent loads.
            p, q = _directions(solver, p)
            alpha = p.T @ r
            u += p @ alpha
            r -= q @ alpha
            steps += 1
            raw = xp.linalg.norm(r, axis=0)
            scaled = xp.linalg.norm(solver.weight[:, None] * r, axis=0)
            moving = (raw > target) | (scaled > scaled_target)
            if steps == maxiter or not bool(moving.any()):
                break
            # Lock converged columns. Project the next block A-orthogonally to P.
            r *= moving
            z = solver._precondition(r)
            p = z - p @ (q.T @ z)
        if restarts:
            u += base
            unchanged = bool(xp.array_equal(u, base))
            del base
