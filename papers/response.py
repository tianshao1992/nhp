"""频响与受迫峰 / Arc-length branches, stationary peaks and interface observables."""

from math import tau

import numpy as np
from scipy.optimize import brentq

from nhp import ArcLengthSolver, NewtonSolver, SolverError
from nhp.forces.analytic.friction import prepare, state_durations
from nhp.forces.events import find_crossings


def turning_phases(q):
    """Find displacement extrema, even on a fully closed high-order channel.

    The gap event detector may return only crossing brackets. Its fixed cuts
    are not a list of stationary phases. Instead bracket sign changes of g'.
    """
    q = np.asarray(q)
    if (
        q.ndim != 2
        or q.shape[1] != 2
        or not len(q)
        or q.dtype.kind not in "fiu"
        or not np.isfinite(q).all()
    ):
        raise ValueError("Expected finite cosine-sine pairs, including DC")
    h = np.arange(len(q), dtype=float)
    slope = np.column_stack((h * q[:, 1], -h * q[:, 0]))
    if not np.any(slope):
        return np.array([0.0])
    phases, moving, _ = find_crossings(slope, slip_rate=True)
    # Represent the periodic cut once. A nonconstant orbit must turn.
    turns = phases[:-1][moving[:-1]]
    if len(turns) < 2:
        raise ArithmeticError("unresolved stationary phases")
    return turns


def solve(hb, hz, seed=None):
    return NewtonSolver(hb, max_iter=32, max_err=1e-10).solve_w_X(tau * hz, seed)


def trace(hb, start, stop, step=2.0, seed=None, limit=600):
    """Track in arc order. Keep reversals in frequency, even across folds."""
    sign = 1 if stop > start else -1
    arc = ArcLengthSolver(
        hb, arc_len=step, weight_w=0.25 / tau, direction=sign, max_iter=16, max_err=1e-9
    )
    w, q = tau * start, solve(hb, start, seed)
    branch = [(start, q)]
    for _ in range(limit):
        w, q = arc.solve_w_X(w, q)
        hz = w.item() / tau
        if (hz - stop) * sign >= 0:
            branch.append((stop, solve(hb, stop, q)))
            return branch
        branch.append((hz, q))
    raise ArithmeticError(f"branch did not reach {stop} Hz, stopped at {branch[-1][0]}")


def crossings(hb, path, target):
    """按弧长顺序找交点，再定频校正 / Correct each crossing at exactly the same frequency."""
    roots = []
    for (left, x), (right, y) in zip(path, path[1:]):
        if min(left, right) <= target < max(left, right):
            seed = x + (y - x) * ((target - left) / (right - left))
            q = solve(hb, target, seed)
            if all((q - r).norm() > 1e-5 for r in roots):
                roots.append(q)
    return sorted(roots, key=lambda q: amplitude(q, 1))


def amplitude(q, dof=0):
    """Modulus of relative motion, µm. At EO4 the axial displacement per blade is half."""
    return q.reshape(-1, 2, 2)[1, :, dof].norm().item()


def contact(hb, q):
    """Event intervals and dissipated work per joint in µJ: π Σ h (T_c b − T_s a)."""
    pairs = q.numpy().reshape(-1, 2, 2)
    projection = prepare(hb.fn, pairs, hb.config.samples)
    states = state_durations(projection)
    opening = sum(dt for mode, dt, _ in states if mode == "open") / tau
    sticking = sum(dt for mode, dt, _ in states if mode == "elastic") / tau
    slip = 1 - opening - sticking
    orders = np.arange(len(pairs))
    work = (
        np.pi
        * orders
        @ (projection.force[:, 0] * pairs[:, 1] - projection.force[:, 1] * pairs[:, 0])
    )
    if abs(work[1]) > 1e-7 or work[0] < -1e-7 or slip < -1e-9:
        raise ArithmeticError(f"invalid joint energy or duration: {work}, {slip}")
    return dict(open=opening, slip=max(0, slip), stick=sticking, loss_uJ=max(0, work[0]))


def slope(hb, hz, q, name="w", dof=0):
    """Implicit dA/dp at fixed frequency, or dA/df in µm/Hz."""
    p = None if name == "w" else getattr(hb.fn, name)
    v = hb.response_derivatives(tau * hz, p, q, None, [name])
    idx = hb.harmonic_slice(dof, 1)
    value = (q[:, idx] * v[:, idx]).sum().item() / amplitude(q, dof)
    return value * tau if name == "w" else value


def peak(hb, guess, seed, dof=0):
    """Solve [R,g] = 0 and independently re-solve both sides of the candidate."""
    solver = NewtonSolver(hb, max_iter=18, max_err=2e-10)
    p = hb.scalar(hb.fn.n0).item()
    w, q = solver.solve_w_p_X(tau * guess, p, "n0", seed, DOF=dof)
    hz = w.item() / tau
    curvature = hb.peak_curvature(w, p, q, "n0", DOF=dof).item()
    if not curvature < 0 or abs(slope(hb, hz, q, dof=dof)) > 1e-6:
        raise ArithmeticError("not a smooth maximum")
    for side in (-1, 1):
        nearby = solve(hb, hz + side * 0.02, q)
        if amplitude(nearby, dof) >= amplitude(q, dof):
            raise ArithmeticError("failed two-sided peak check")
    return hz, q


def locate(hb, path, dof=0):
    """Bracket with arc samples, then correct an actual local peak, never return a grid maximum."""
    i = int(np.argmax([amplitude(q, dof) for _, q in path]))
    if i == 0 or i == len(path) - 1:
        raise ArithmeticError("peak not bracketed in search window")
    guess, seed = path[i]
    try:
        return peak(hb, guess, seed, dof)
    except (ArithmeticError, SolverError):

        def at(hz):
            return slope(hb, hz, solve(hb, hz, seed), dof=dof)

        left, right = sorted((path[i - 1][0], path[i + 1][0]))
        hz = brentq(at, left, right)
        return peak(hb, hz, solve(hb, hz, seed), dof)


def peak_derivative(hb, hz, q, name):
    """驻点的总导数 / [R, g]_(q,ω) z_p = −[R, g]_p, output Hz and single-blade µm."""
    if hb.model.eo % 8 != 4:
        raise ValueError("half the axial jump gives the blade mean only for EO4 modulo eight")
    value = hb.scalar(getattr(hb.fn, name))
    residual, derivative = hb.peak_equilibrium(
        q, hb.scalar(tau * hz), (name, value), 0, True, vary_parameter=True
    )
    if residual.abs().max() > 1e-6:
        raise ArithmeticError("sensitivity requires a corrected peak")
    jac = derivative[0].numpy()
    dz = np.linalg.solve(jac[:, :-1], -jac[:, -1])
    idx = hb.harmonic_slice(0, 1)
    da = q.numpy()[0, idx] @ dz[idx] / (2 * amplitude(q))
    return dz[-1] / tau, da


def follow(hb, previous=None):
    """Correct the previous peak, falling back to a local arc search when necessary."""
    if previous is not None:
        try:
            hz, q = peak(hb, *previous)
            if 2550 < hz < 2960:
                return hz, q
        except (SolverError, ArithmeticError):
            pass
    return locate(hb, trace(hb, 2550, 2960, step=4))
