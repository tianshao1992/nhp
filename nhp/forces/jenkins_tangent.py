"""双切向离散返回映射 / Local Jacobians for jenkins.project, including lift-off.

Inputs and outputs are force coefficients *before* sharing out the contact area.
Differentiate the converged history, not the iterations used to find it.
"""

import warnings
from math import tau

import numpy as np

from .analytic.fourier import basis, interval_matrix, sampled_basis, weights
from .events import find_crossings, windows_from_cuts
from .jenkins import _coefficients, _disk_history, _periodic, _return_units, _stick
from .jenkins import project as reference
from .jenkins_windows import single_windows


class TangentError(ArithmeticError):
    """Switch, grazing or an ill-conditioned periodic history."""


def _windows(normal, keep, tol, derive):
    """识别擦边。Use the same stationary cuts and wrap-around as closed_windows."""
    nh = (len(keep) + 1) // 2
    pairs = np.zeros(2 * nh)
    pairs[keep] = normal
    phase, _, closed = find_crossings(pairs.reshape(nh, 2))
    arcs, whole = windows_from_cuts(phase, closed)
    grazing = False
    if derive:
        near = np.abs(basis(phase, nh) @ pairs) <= tol
        grazing = np.any(np.abs(basis(phase[near], nh, 1) @ pairs) <= tol)
    return None if whole else arcs, grazing


def _batches(count, samples, w):
    """限制临时相位导数数组。Bound work arrays in (point, phase, harmonic)."""
    size = max(1, 2**18 // (samples * w))
    for start in range(0, count, size):
        yield slice(start, start + size)


def _path_jac(grid):
    """At fixed phases, d(N,E₁,E₂)/dq = I₃ ⊗ B(θ)."""
    n, m, w = grid.shape
    dx = np.zeros((n, m, 3, 3 * w))
    for k in range(3):
        dx[:, :, k, k * w : (k + 1) * w] = grid
    return dx


def _mean_jac(e, r, c, target, grid, mu, tol):
    """直流试算力到圆盘交集的投影。One active disk or two transverse boundaries."""
    dist = np.linalg.norm(e + c, axis=1)
    active = np.flatnonzero(np.abs(dist - r) <= tol)
    w = grid.shape[1]
    if w == 1:
        active = active[:1]
    if len(active) not in (1, 2) or np.min(dist[active]) <= tol:
        return None
    dx = _path_jac(grid[None, active])[0]
    dr, de = mu * dx[:, 0], dx[:, 1:]
    # The disk centers move with AC only. Differentiate the projected mean
    # directly, avoiding cancellation against the identity for distant targets.
    ac = de.copy()
    ac[:, :, [w, 2 * w]] = 0
    u = (e[active] + c) / dist[active, None]
    if len(active) == 1:
        j = active[0]
        a = (r[j] / np.hypot(*(e[j] + target))) * (np.eye(2) - u.T @ u)
        return a @ de[0] - ac[0] + u.T @ dr
    if abs(np.linalg.det(u)) < 1e-8 or np.min(np.linalg.solve(u.T, target - c)) <= tol:
        return None
    return np.linalg.solve(u, dr - np.einsum("bi,bij->bj", u, ac))


def _sweep(elastic, radius, shear, dx, mu, tol, periodic):
    """dTⱼ = Aⱼ (dTⱼ₋₁ + dEⱼ − dEⱼ₋₁) + uⱼ dRⱼ. Open ends have T=dT=0."""
    e, t = elastic.swapaxes(1, 2), shear.swapaxes(1, 2)
    trial = e + np.roll(t - e, 1, axis=1)
    length = np.linalg.norm(trial, axis=2)
    ambiguous = abs(length - radius) <= tol[:, None]
    slide = length > radius
    if not periodic:
        ambiguous[:, [0, -1]] = False
        slide[:, [0, -1]] = False
    u = np.zeros_like(trial)
    u[slide] = trial[slide] / length[slide, None]
    a = np.eye(2) - u[..., None] * u[..., None, :]
    a[slide] *= (radius[slide] / length[slide])[:, None, None]
    de = dx[:, :, 1:]
    b = a @ (de - np.roll(de, 1, axis=1)) + mu * u[..., None] * dx[:, :, :1]
    if not periodic:
        a[:, [0, -1]], b[:, [0, -1]] = 0, 0

    # 两个附加列传播初始切力。The final 2×2 block gives the homogeneous map Q.
    n, m, _, p = b.shape
    bad = ambiguous.any(axis=1)
    result = np.empty((n, m, 2, p + (2 if periodic else 0)))
    prev = np.zeros_like(result[:, 0])
    if periodic:
        prev[:, :, p:] = np.eye(2)
    for j in range(m):
        current = result[:, j]
        np.matmul(a[:, j], prev, out=current)
        current[:, :, :p] += b[:, j]
        prev = current
    if periodic:
        system = np.eye(2) - prev[:, :, p:]
        bad |= np.linalg.svd(system, compute_uv=False)[:, -1] < 1e-8
        system[bad] = np.eye(2)
        initial = np.linalg.solve(system, prev[:, :, :p])
        result[..., :p] += result[..., p:] @ initial[:, None]
    return result[..., :p], bad


def _disk_tol(e, r):
    return 2e-10 * np.maximum(1, np.maximum(np.max(abs(e), axis=(1, 2)), r.max(axis=1)))


def _full(trial, dc, law, keep, result, jac, bad, backend):
    """Full-period stick, shifted stick and sliding histories."""
    force, opened, slipped, defect = result
    full = opened == 0
    nh = (len(keep) + 1) // 2
    grid, transform = sampled_basis(nh, law.samples)
    grid = grid[:, keep]
    # dT/dq is unchanged by simultaneous scaling of input and output.
    elastic, limit, unit, target, distance = _disk_history(trial, grid, dc, law, full)
    tol = _disk_tol(elastic, limit)
    excess = (distance - limit).max(axis=1)
    bad |= full & (np.abs(excess) <= tol)
    points = np.flatnonzero(full & (excess > 0))
    if not len(points):
        return
    stuck, mean = _stick(elastic[points], limit[points], target[points], distance[points])
    force[points[stuck], 1:, 0] = mean[stuck] * unit[points[stuck], None]
    w = len(keep)
    if jac is not None:
        for i, c in zip(points[stuck], mean[stuck]):
            block = _mean_jac(elastic[i].T, limit[i], c, target[i], grid, law.mu, tol[i])
            if block is None:
                bad[i] = True
            else:
                jac[i, [w, 2 * w]] = block
    idx = points[~stuck]
    if len(idx):
        e, r = elastic[idx], limit[idx]
        resident = getattr(backend, "full_period", None)
        if resident is not None:
            dx = None if jac is None else _path_jac(grid[None])
            rejected = np.zeros(len(idx), dtype=bool)
            for batch in _batches(len(idx), law.samples, w):
                sites = idx[batch]
                projected = resident(e[batch], r[batch], transform[keep], dx, law.mu, tol[sites])
                if projected is None:
                    break  # Recompute the whole group with the original closure below.
                f, gap, slipped[sites], blocks, switch = projected
                force[sites, 1:] = f * unit[sites, None, None]
                defect[sites] = gap * unit[sites]
                if jac is not None:
                    jac[sites, w:] = blocks
                    rejected[batch] = switch
            else:
                bad[idx] |= rejected
                return
        shear, gap, slipped[idx] = _periodic(e, r, law.cycle, backend=backend)
        defect[idx] = gap * unit[idx]
        force[idx, 1:] = (shear @ transform[keep].T) * unit[idx, None, None]
        if jac is not None:
            sweep = _sweep if backend is None else backend.sweep
            dx = _path_jac(grid[None])
            for batch in _batches(len(idx), law.samples, w):
                sites = idx[batch]
                dt, switch = sweep(e[batch], r[batch], shear[batch], dx, law.mu, tol[sites], True)
                bad[sites] |= switch
                jac[sites, w:] = (transform[keep] @ dt.swapaxes(1, 2)).reshape(
                    len(sites), 2 * w, -1
                )


def _arc(trial, law, keep, tol, left, right, derive, backend):
    """Batch closed windows. 法向区间矩精确，切向保留原积分规则。"""
    n, _, w = trial.shape
    nh = (w + 1) // 2
    moment = np.array([interval_matrix(nh, a, b)[np.ix_(keep, keep)] for a, b in zip(left, right)])
    force = np.zeros_like(trial)
    force[:, 0] = (moment @ trial[:, 0, :, None])[..., 0]
    jac = None
    if derive:
        jac = np.zeros((n, 3 * w, 3 * w))
        jac[:, :w, :w] = moment
    if law.mu == 0:
        return force, np.zeros(n, bool), jac, np.zeros(n, bool)
    phase = np.linspace(left, right, law.samples + 1, axis=1)
    grid = basis(phase, nh)[..., keep]
    path = trial @ grid.swapaxes(1, 2)
    elastic = path[:, 1:]
    radius = law.mu * np.maximum(path[:, 0], 0)
    radius[:, [0, -1]] = 0
    cycle = law.cycle if backend is None else backend.cycle
    e, r, unit = _return_units(elastic, radius, law)
    scaled, _, slip = cycle(e, r, -e[:, :, 0])
    shear = scaled * unit[:, None, None]

    # H>1: project E(θ)−E(a) exactly and sample only the remainder.
    stick = trial[:, 1:].copy()
    stick[:, :, 0] -= elastic[:, :, 0]
    remainder = shear - stick @ grid.swapaxes(1, 2)
    if nh == 2:
        error = abs(scaled - (e - e[:, :, :1])).max(axis=(1, 2))
        exact = (~slip) & (error < 1e-11)
        stick[~exact] = 0
        remainder[~exact] = shear[~exact]
    weight = ((right - left) / law.samples)[:, None, None] * weights(nh)[keep]
    h = grid * weight
    h[:, [0, -1]] *= 0.5
    force[:, 1:] = stick @ moment.swapaxes(1, 2) + remainder @ h
    if not derive:
        return force, slip, None, None

    # dθ = −B(θ)/N′(θ) at the two normal events. Interpolate inside the window.
    dg = basis(phase, nh, 1)[..., keep]
    slope = dg @ trial.swapaxes(1, 2)
    divisor = slope[:, [0, -1], 0]
    bad = np.min(np.abs(divisor), axis=1) <= tol
    divisor[bad] = 1
    ends = -grid[:, [0, -1]] / divisor[..., None]
    angle = np.linspace(ends[:, 0], ends[:, 1], law.samples + 1, axis=1)
    dx = _path_jac(grid)
    dx[..., :w] += slope[..., None] * angle[:, :, None]
    sweep = _sweep if backend is None else backend.sweep
    dt, switch = sweep(e, r, scaled, dx, law.mu, _disk_tol(e, r), False)
    bad |= switch
    if nh == 2:
        # At exact stick the original H=1 rule switches quadrature.
        bad |= exact
    else:
        ds = np.broadcast_to(np.eye(3 * w)[w:], (n, 2 * w, 3 * w)).copy()
        ds[:, [0, w]] -= dx[:, 0, 1:]
        jac[:, w:] = (moment[:, None] @ ds.reshape(n, 2, w, -1)).reshape(n, 2 * w, -1)
        # Leibniz: S(a)=0, upper limit contributes S(b) W B(b) db.
        end = (stick @ grid[:, -1, :, None]) * (weights(nh)[keep] * grid[:, -1])[:, None]
        jac[:, w:, :w] += end.reshape(n, 2 * w, 1) * ends[:, 1, None]
        dt -= dx[:, :, 1:] - dx[:, :1, 1:]

    # 梯形求积同时微分被积函数、基函数和弧长。
    jac[:, w:] += (h.swapaxes(1, 2)[:, None] @ dt.swapaxes(1, 2)).reshape(n, 2 * w, -1)
    dh = dg * weight
    dh[:, [0, -1]] *= 0.5
    change = (ends[:, 1] - ends[:, 0]) / (right - left)[:, None]
    jac[:, w:, :w] += (remainder @ h).reshape(n, 2 * w, 1) * change[:, None]
    jac[:, w:, :w] += (
        dh.swapaxes(1, 2)[:, None] @ (remainder[..., None] * angle[:, None])
    ).reshape(n, 2 * w, w)
    return force, slip, jac, bad


def _evaluate(q, law, derive, backend=None, fast_windows=False):
    if backend is not None and law.method != "return":
        raise ValueError("Custom sweeps require the sampled return method")
    n, _, w = q.shape
    keep = np.r_[0, 2 : w + 1]
    trial = q.copy()
    trial[:, 0, 0] += law.preload
    trial[:, 1:, 0] = 0  # Retain the bias separately only for full-period stick.
    force = q.copy()  # exact normal increment for a fully closed cycle
    opened, slipped, defect = np.zeros(n), np.zeros(n, bool), np.zeros(n)
    jac = np.tile(np.eye(3 * w), (n, 1, 1)) if derive else None
    # Normal grazing depends only on the normal history, not on shear.
    tol = 2e-10 * np.max(abs(trial[:, 0]), axis=1)
    mean = trial[:, 0, 0]
    radius = np.hypot(trial[:, 0, 1::2], trial[:, 0, 2::2]).sum(axis=1)
    bad = np.zeros(n, bool)
    opened[mean < -radius - tol] = 1
    windows = []
    possible = np.flatnonzero(abs(mean) <= radius + tol)
    simple = {}
    if fast_windows and w > 3 and len(possible) > 1:
        simple = single_windows(trial[possible, 0], tol[possible])
    for row, i in enumerate(possible):
        if row in simple:
            arcs = [simple[row]]
        elif w == 3:
            bad[i] = abs(abs(mean[i]) - radius[i]) <= tol[i]
            if abs(mean[i]) < radius[i]:
                center = np.arctan2(trial[i, 0, 2], trial[i, 0, 1])
                half = np.arccos(-mean[i] / radius[i])
                arcs = [(center - half, center + half)]
            else:
                arcs = None if mean[i] > 0 else []
        else:
            arcs, bad[i] = _windows(trial[i, 0], keep, tol[i], derive)
        if arcs is not None:
            opened[i] = 1 - sum(b - a for a, b in arcs) / tau
            windows.extend((i, a, b) for a, b in arcs)
    full = opened == 0
    force[~full] = 0
    if derive:
        jac[~full] = 0
    for batch in _batches(len(windows), law.samples + 1, w):
        idx, left, right = map(np.array, zip(*windows[batch]))
        f, slip, j, switch = _arc(trial[idx], law, keep, tol[idx], left, right, derive, backend)
        np.add.at(force, idx, f)
        np.logical_or.at(slipped, idx, slip)
        if derive:
            np.add.at(jac, idx, j)
            np.logical_or.at(bad, idx, switch)
    result = (force, opened, slipped, defect)
    if law.mu == 0:
        force[:, 1:] = 0
        slipped[:] = False
        if derive:
            jac[:, w:] = 0
    elif np.any(full):
        _full(trial, q[:, 1:, 0], law, keep, result, jac, bad, backend)
    force[~full, 0, 0] -= law.preload
    return result, jac, bad


def project(q, law, *, backend=None, fast_windows=False):
    """Same output as jenkins.project, batching simultaneous recontact windows."""
    q = _coefficients(q, law)
    if backend is None and (q.shape[-1] == 3 or law.method != "return"):
        return reference(q, law)
    return _evaluate(q, law, False, backend, fast_windows)[0]


def project_and_tangent(q, law, *, fallback=None, backend=None, fast_windows=False):
    """Return (*project(q, law), blocks). Optional fallback is an absolute FD step (N)."""
    q = _coefficients(q, law)
    if fallback is not None and (not np.isfinite(fallback) or fallback <= 0):
        raise ValueError("Expected a positive finite fallback step")
    if law.method == "continuous":
        if law.transfer:
            from .jenkins_transfer import project_and_tangent as periodic_transfer

            return periodic_transfer(q, law)
        from .jenkins_variation import continuous_tangent

        return continuous_tangent(q, law, rtol=law.rtol, panels=law.samples)
    analytic = law.method == "return"
    result, jac, bad = _evaluate(q, law, analytic, backend, fast_windows)
    if not analytic:
        bad[:] = True
        jac = np.empty((len(q), 3 * q.shape[2], 3 * q.shape[2]))
    if bad.any():
        message = (
            f"Ambiguous or unsupported Jenkins tangent at points {np.flatnonzero(bad).tolist()}"
        )
        if fallback is None:
            raise TangentError(message)
        warnings.warn(
            f"{message}. Central differences with step {fallback:g} N", RuntimeWarning, stacklevel=2
        )
        subset = q[bad]
        for k, direction in enumerate(np.eye(jac.shape[1])):
            delta = fallback * direction.reshape(q.shape[1:])
            diff = reference(subset + delta, law)[0] - reference(subset - delta, law)[0]
            jac[bad, :, k] = diff.reshape(len(subset), -1) / (2 * fallback)
    return *result, jac


def tangent(q, law, *, fallback=None):
    """Independent blocks dF/dq in C order (point, 3w, 3w), w=1+2H."""
    return project_and_tangent(q, law, fallback=fallback)[-1]


def preload_derivative(blocks):
    """偏导 ∂F/∂P at fixed q. Subtract the reference preload in the normal DC."""
    blocks = np.asarray(blocks, dtype=float)
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or blocks.shape[1] % 6 != 3:
        raise ValueError("Expected (points, 3w, 3w) with w odd")
    derivative = blocks[:, :, 0].reshape(len(blocks), 3, blocks.shape[1] // 3).copy()
    derivative[:, 0, 0] -= 1
    return derivative
