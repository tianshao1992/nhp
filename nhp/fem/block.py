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


def _initial_block(x0, shape, empty):
    """Keep the supplied host iterate in physical units, including for weak loads."""
    if x0 is None:
        return None
    x = np.asarray(x0)
    if x.shape != shape or x.dtype.kind not in "iuf":
        raise ValueError("Expected a finite real initial block with the same shape as b")
    x = np.array(x, dtype=float, copy=True)
    if not np.isfinite(x).all():
        raise ValueError("Expected a finite real initial block with the same shape as b")
    x[:, empty] = 0.0  # Zero RHS has a known exact solution for SPD A.
    return x if x.any() else None


def _project_history(reuse, b):
    """Fit normalized loads and transfer the coefficients to physical solutions."""
    if not isinstance(reuse, tuple) or len(reuse) != 2:
        raise ValueError("Expected reuse=(previous_loads, previous_solutions)")
    loads, solutions = map(np.asarray, reuse)
    if (
        loads.ndim != 2
        or loads.shape != solutions.shape
        or len(loads) != len(b)
        or not loads.size
        or any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in (loads, solutions))
    ):
        raise ValueError("Expected matching finite real history blocks with the current row count")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        loads, solutions = loads.astype(float, copy=False), solutions.astype(float, copy=False)
        size = np.max(abs(loads), axis=0)
        use = size > 0
        if not use.any():
            return None
        size = size[use]
        scale = np.max(abs(b), axis=0)
        scale[scale == 0] = 1.0
        # Each column has its own physical scale. In particular a strong
        # reference load must not hide an independent weak one in the SVD.
        coeff = np.linalg.lstsq(loads[:, use] / size, b / scale, rcond=None)[0]
        x = ((solutions[:, use] / size) @ coeff) * scale
        x[:, ~np.any(b, axis=0)] = 0.0
        return x if np.isfinite(x).all() else None


def _check_block(solver, b, x, amp, nb, ns, rtol):
    true = _checked_residual(
        solver.host, x, b, solver.scale, rtol * nb * amp, rtol * ns * amp, solver._roundoff
    )
    true /= amp
    raw = _column_norms(true) / nb
    scaled = _column_norms(solver.scale[:, None] * true) / ns
    if not np.isfinite([raw, scaled]).all():
        raise ArithmeticError("Non-finite true residual")
    return true, raw, scaled


def _reuse_block(solver, b, reuse, amp, nb, ns, rtol):
    # Locking just a subset of the columns can thin the search space and
    # increase the step count. Reuse the entire result or solve from scratch.
    try:
        x = _project_history(reuse, b)
        if x is None:
            return None
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            _, raw, scaled = _check_block(solver, b, x, amp, nb, ns, rtol)
    except (ArithmeticError, np.linalg.LinAlgError):
        # Arithmetic failure in the optional prediction does not consume any
        # Krylov iterations. Errors on the ordinary cold path still propagate.
        return None
    if (raw <= rtol).all() and (scaled <= rtol).all():
        return BlockPCGResult(x, 0, raw, scaled, 0, True)
    return None


def block_pcg(solver: PCG, b, *, x0=None, reuse=None, rtol=1e-8, maxiter=1500):
    """Solve AX=B for a narrow host block, reusing a CPU or CUDA PCG instance.

    Each step mixes all loads. Both returned residuals are per-column ratios
    on the original host matrix. 零载荷返回零解，每列都达标才报告收敛。
    Optional x0 is a finite real host block shaped like b. Both final tests
    use the original load norms, never those of b - A @ x0. A zero initial
    block follows the original cold path. Inputs are not modified.

    Alternatively, reuse=(loads, solutions) supplies two previous host
    blocks of identical shape (n, k), in the same physical coordinates.
    Fit the new loads in their normalized span. Return a zero-step solution
    only if both true residuals pass for every predicted column under the
    current matrix. Otherwise run the full cold block, preserving maxiter.
    This adds a host least-squares problem and a residual check.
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
    if reuse is not None:
        if x0 is not None:
            raise ValueError("Supply either x0 or reuse, not both")
        result = _reuse_block(solver, b, reuse, amp, nb, ns, rtol)
        if result is not None:
            return result
    xp = solver.xp
    t = solver.t
    start = _initial_block(x0, b.shape, empty)
    if start is None:
        u = xp.zeros(b.shape) if t is None else t @ (t.T @ xp.asarray(rhs))
    elif t is not None:
        # Preserve motion outside the coarse space. 粗空间只校正初始缺陷。
        defect = _checked_residual(
            solver.host, start, b, solver.scale, rtol * nb * amp, rtol * ns * amp, solver._roundoff
        )
        start += _host(t @ (t.T @ xp.asarray(defect / amp))) * amp
        del defect
    del rhs
    steps = restarts = 0
    unchanged = False
    while True:
        x = _host(u) * amp if start is None else start
        true, raw, scaled = _check_block(solver, b, x, amp, nb, ns, rtol)
        active = (raw > rtol) | (scaled > rtol)
        if not active.any() or steps == maxiter or unchanged:
            return BlockPCGResult(x, steps, raw, scaled, restarts, not active.any())

        restarts += int(steps > 0)
        target, scaled_target = rtol * nb, rtol * ns
        if restarts:
            target = np.minimum(rtol, 0.1 * raw) * nb
            scaled_target = np.minimum(rtol, 0.1 * scaled) * ns
        true *= active
        if start is not None:
            # 初猜很差时，归一化缺陷的平方仍可能溢出。Scale the correction
            # and both thresholds together, keeping amp * gain representable.
            ratio = np.maximum(1.0, np.maximum(raw, scaled))
            room = bounds.maxexp - np.frexp(amp)[1]
            gain = np.ldexp(np.ones_like(ratio), np.minimum(np.frexp(ratio)[1] - 1, room))
            true /= gain
            # Recheck the sum before chasing digits lost in a large correction.
            # 只提前回代，最终接受仍用原始载荷和用户容差。
            target = np.maximum(target, 8 * bounds.eps * raw * nb) / gain
            scaled_target = np.maximum(scaled_target, 8 * bounds.eps * scaled * ns) / gain
            u = xp.zeros(b.shape)
        elif restarts:
            # Accumulate the block correction before adding it to the previous iterate.
            base, u = u, xp.zeros_like(u)
        target, scaled_target = xp.asarray(target), xp.asarray(scaled_target)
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
        if start is not None:
            # 回到原方程逐列验收。Adding a large correction can lose small digits.
            start = x + _host(u) * (amp * gain)
            unchanged = np.array_equal(start, x)
            del u
        elif restarts:
            u += base
            unchanged = bool(xp.array_equal(u, base))
            del base
