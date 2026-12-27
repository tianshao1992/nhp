"""HB 初值的时域复核 / Validate a candidate by shooting and a free event replay."""

from dataclasses import dataclass, replace
from math import tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

from research.sparse_solvers.contact_branch import CASES
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_shooting import SIZE, _audit, _Cycle, _seed


def _hidden_entry(sol, normal):
    """Find a positive trial force between two negative open-step endpoints."""
    for peak in sol.t_events[1]:
        vmax = normal(sol.sol(peak))
        if abs(vmax) <= 1e-10:
            raise ArithmeticError("Unresolved grazing in independent replay")
        if vmax > 0:
            i = np.searchsorted(sol.t, peak) - 1
            if i < 0 or normal(sol.y[:, i]) >= 0:
                raise ArithmeticError("Unbracketed recontact before a positive maximum")
            return brentq(lambda t: normal(sol.sol(t)), sol.t[i], peak, xtol=5e-15)
    return None


def integrate(initial, start, k, *, case=CASES[31], samples=None, step_scale=1.0, check_peaks=True):
    """Independent DOP853 integration. Detect the next event without a prescribed phase."""
    law = case.law(k)
    if not 0 < step_scale <= 1:
        raise ValueError("Choose 0 < step_scale <= 1")
    fe, ports, loads = chain(4)
    vt, vn = ports.toarray().T
    K, C, L = fe.K.toarray(), fe.C.toarray(), loads.toarray()
    end, left, state = start + tau, start, initial
    mode, offset = "open", 0.0
    edges, modes = [], []
    sign = {"positive": 1, "negative": -1}

    def normal(s):
        return law.n0 + k * (vn @ s[:8])

    def shear(s):
        if mode == "open":
            return 0.0
        if mode == "elastic":
            return law.kx * (vt @ s[:8]) + offset
        return sign[mode] * law.mu * normal(s)

    def rhs(t, s):
        b = L @ np.array([np.cos(t), np.sin(t)]) - C @ s[8:] - K @ s[:8]
        b -= vt * shear(s) + vn * ((normal(s) if mode != "open" else 0) - max(law.n0, 0))
        return np.concatenate((s[8:], b)) / case.omega

    def switch(t, s):
        if mode == "elastic":
            # 入粘着时两个边界重合。The incoming zero is not a slip onset.
            return 1e-16 if t == left else law.mu * normal(s) - abs(shear(s))
        return normal(s)

    def release(t, s):
        return sign[mode] * law.kx * (vt @ s[8:]) - law.mu * k * (vn @ s[8:])

    def maximum(t, s):
        return vn @ s[8:]

    switch.terminal = release.terminal = True
    release.direction = maximum.direction = -1
    for _ in range(40):
        modes.append(mode)
        switch.direction = 1 if mode == "open" else -1
        events = [switch, release] if mode in sign else [switch]
        check_open = check_peaks and mode == "open"
        if check_open:
            events.append(maximum)
        sol = solve_ivp(
            rhs,
            (left, end),
            state,
            events=events,
            method="DOP853",
            dense_output=check_open or samples is not None,
            atol=3e-15,
            rtol=3e-13,
            max_step=step_scale * (0.0125 if mode == "open" else 0.002),
        )
        if not sol.success or sol.t[-1] <= left:
            raise ArithmeticError("Time integration did not advance")
        # 两次过零可能同在一个步内。Discard any open propagation beyond an earlier entry.
        entry = _hidden_entry(sol, normal) if check_open else None
        stop = sol.t[-1] if entry is None else entry
        if samples is not None:
            phases, values = samples
            mask = (phases >= left) & (phases < stop)
            if mask.any():
                values[mask] = (ports.T @ sol.sol(phases[mask])[:8]).T
        left, state = stop, sol.y[:, -1] if entry is None else sol.sol(entry)
        if sol.status == 0 and entry is None:
            return state, modes, edges
        edges.append(left)
        if mode == "open":
            speed = law.kx * (vt @ state[8:])
            offset = -law.kx * (vt @ state[:8])
            if abs(speed) < law.mu * k * (vn @ state[8:]):
                mode = "elastic"
            else:
                mode = "positive" if speed > 0 else "negative"
        elif mode == "elastic":
            mode = "positive" if shear(state) > 0 else "negative"
        elif len(sol.t_events[1]):
            offset = shear(state) - law.kx * (vt @ state[:8])
            mode = "elastic"
        else:
            mode = "open"
    raise ArithmeticError("Unexpected number of events")


@dataclass(frozen=True)
class Reference:
    events: tuple
    radius: float
    growth: float
    closure: float
    phase: float
    fd_radius: float | None
    displacement: np.ndarray


def replay(case, k, out, *, difference=False, step_scale=1.0):
    """Fit a periodic orbit, then integrate without supplying the switching times.

    HB provides the topology and initial guess only. An admissible shooting
    solution can still differ from the original candidate. Check the match separately.
    """
    law = case.law(k)
    start, modes, seed = _seed(law, case.omega, out.x, out.displacement)
    cycle = _Cycle(law, case.omega, start, modes)
    state = root(cycle.match, seed, method="lm", jac=True, tol=1e-12, options={"maxiter": 120}).x
    check = _audit(replace(case, target=k), cycle, state, samples=512, difference=difference)
    if not check["passed"]:
        raise ArithmeticError(check["error"])
    # 从相同截面自由积分，重新检测次序与相位。Fourier coefficients are a separate check.
    count = max(8192, 32 * len(out.displacement))
    phases = start + tau * np.arange(count) / count
    ports = np.full((count, 2), np.nan)
    end, signs, edges = integrate(
        state[:SIZE], start, k, case=case, samples=(phases, ports), step_scale=step_scale
    )
    if signs != modes or not np.isfinite(ports).all():
        raise ArithmeticError("Independent event replay changed the topology or missed samples")
    error = np.max(abs(state[cycle.n :] - edges))
    closure = np.max(abs(end - state[:SIZE]))
    if not max(error, closure) <= 1e-8:
        raise ArithmeticError("Independent event replay failed timing or closure")
    # Remove the artificial phase shift caused by cutting the period in an open gap.
    n = len(out.displacement)
    d = np.fft.rfft(ports, axis=0)[:n] * (2 / count)
    d[0] *= 0.5
    d *= np.exp(-1j * start * np.arange(n))[:, None]
    events = tuple(zip(signs[1:], edges, strict=True))
    return Reference(
        events, check["radius"], check["growth"], closure, error, check["fd_radius"], d
    )
