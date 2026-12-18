"""Floquet blocks for a two-axis Jenkins contact with one-way normal coupling.

仅适用于法向不受切向影响、线性矩阵对角、滑块每周发生滑移或分离的模型。
The event sequence is reconstructed from a regular harmonic-balance orbit.
"""

import numpy as np
from scipy.linalg import eig, expm, expm_frechet

from ..forces import Friction
from ..forces.analytic.friction import prepare, state_durations
from .sensitivity import SensitivitySolver

PARAMETERS = ("kx", "ky", "n0", "mu")


def _segment(duration, stiffness, mass, damping, support, stick, *, derivatives):
    """机械变分的两个初值列 / The third state holds the entry displacement.

    During stick, δT = kx(δx - δx_entry) for purely tangential perturbations.
    Normal motion only sees a piecewise linear stiffness.
    """
    a = np.array([[0, 1, 0], [-support / mass, -damping / mass, 0], [0, 0, 0]])
    dk = np.zeros_like(a)
    dk[1] = [-1 / mass, 0, float(stick) / mass]
    a += stiffness * dk
    start = np.array([[1, 0], [0, 1], [1, 0]])
    if not derivatives:
        return (expm(a * duration) @ start)[:2], None, None
    if stiffness:
        f, df = expm_frechet(a * duration, dk * duration)
    else:
        f, df = expm(a * duration), np.zeros_like(a)
    return (f @ start)[:2], (a @ f @ start)[:2], (df @ start)[:2]


def _exponents(flow, derivatives, period):
    """Return both Floquet exponents and their fixed-frequency derivatives."""
    z, left, right = eig(flow, left=True)
    if abs(z[0] - z[1]) < 1e-8 or min(abs(z)) < 1e-12:
        raise ValueError("multiple or vanishing multiplier")
    order = np.lexsort((-z.imag, -np.abs(z)))
    dl = np.empty((2, len(derivatives)), dtype=complex)
    for i in range(2):
        ell, r = left[:, i].conj(), right[:, i]
        dl[i] = (ell @ derivatives @ r) / (period * z[i] * (ell @ r))
    return np.log(z[order]) / period, dl[order]


def _orbit(problem, omega, coefficients, *, derivatives):
    """Reconstruct a cycle with at least one slip or separation interval."""
    fn = problem.fn
    w = problem.scalar(omega)
    omega = w.item()
    matrices = problem.model.M, problem.model.C, problem.model.K
    if not (
        isinstance(fn, Friction)
        and fn.a0 is None
        and fn.integration == "event"
        and tuple(fn.DOF) == (0, 1)
        and problem.Nf == 2
    ):
        raise ValueError("requires a two-axis event Jenkins contact in (x, y) order")
    if (
        not all(float(problem.model.M[i, i]) > 0 for i in (0, 1))
        or any(a[0, 1] != 0 or a[1, 0] != 0 for a in matrices)
        or not all(float(getattr(fn, name)) > 0 for name in ("kx", "ky", "mu"))
        or not 0 < omega < np.inf
    ):
        raise ValueError("requires diagonal M, C, K and positive stiffness, friction and frequency")
    if derivatives and not float(fn.n0) > 0:
        raise ValueError("contact_modes requires a positive preload")

    q = problem.coefficients(coefficients)
    projection = prepare(fn, q.cpu().numpy().reshape(-1, 2, 2), problem.config.samples)
    intervals = state_durations(projection)
    if all(state == "elastic" for state, _, _ in intervals):
        raise ValueError("permanently stuck slider retains an independent memory state")
    return w, q, projection, intervals


def _flows(problem, omega, projection, intervals, directions=None):
    """周期传递矩阵与可选的参数导数 / One monodromy block per axis."""
    matrices = problem.model.M, problem.model.C, problem.model.K
    for axis in (0, 1):
        mass, damping, support = [float(a[axis, axis]) for a in matrices]
        flow = np.eye(2)
        dp = None if directions is None else np.zeros((4, 2, 2))
        for state, angle, gradient in intervals:
            active = state == "elastic" if axis == 0 else state != "open"
            k = projection.parameter_values[axis] if active else 0.0
            f, ft, fk = _segment(
                angle / omega,
                k,
                mass,
                damping,
                support,
                axis == 0,
                derivatives=directions is not None,
            )
            if directions is not None:
                # D_p(P_n ... P_1) includes moving stick, slip and separation times.
                dt = gradient @ directions / omega
                df = dt[:, None, None] * ft
                df[axis] += fk
                dp = df @ flow + f @ dp
            flow = f @ flow
        yield flow, dp


def contact_growth(problem, omega, coefficients) -> float:
    """固定轨道的最大增长率 / Return log ρ(Φ) / T for any signed preload.

    Only the two mechanical blocks are needed. No parameter sensitivity is
    required at zero preload or when multipliers coincide.
    """
    w, _, projection, intervals = _orbit(problem, omega, coefficients, derivatives=False)
    flows = _flows(problem, w.item(), projection, intervals)
    radius = max(np.max(abs(np.linalg.eigvals(flow))) for flow, _ in flows)
    return float(np.log(radius) * w.item() / (2 * np.pi))


def contact_modes(problem, omega, coefficients):
    """Return modal data for x and y, the response gradient and the event sequence.

    The two diagonal blocks determine the four mechanical multipliers. They
    do not give coupled mode shapes. Parameter columns are kx, ky, n0 and mu.
    """
    w, q, projection, intervals = _orbit(problem, omega, coefficients, derivatives=True)
    # R_q q_p = -R_p. Use the selected derivative backend for the orbit.
    if problem.config.derivatives == "analytic":
        jac = projection.jacobian
        dq = np.linalg.solve(problem.matrix(w)[0].cpu().numpy() + jac[:, :-4], -jac[:, -4:])
    else:
        solver = SensitivitySolver(problem)
        dq = np.column_stack(
            [solver.solve1(w, q, name).cpu().numpy().ravel() for name in PARAMETERS]
        )
    directions = np.vstack((dq, np.eye(4)))
    flows = _flows(problem, w.item(), projection, intervals, directions)
    modes = [_exponents(flow, dp, 2 * np.pi / w.item()) for flow, dp in flows]
    return modes, dq, [(state, angle) for state, angle, _ in intervals]
