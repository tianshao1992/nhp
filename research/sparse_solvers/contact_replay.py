"""HB 初值的时域复核 / Validate a candidate by shooting and a free event replay."""

from dataclasses import dataclass, replace
from math import tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

from research.sparse_solvers.contact_branch import CASES
from research.sparse_solvers.contact_duration import width_point
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_shooting import SIZE, _audit, _Cycle, _seed


def _normal_event(value, slope, elapsed):
    """Divide out the known zero at separation or recontact. 消去区间起点的单根。"""
    return slope if elapsed == 0 else value / elapsed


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


def integrate(
    initial,
    start,
    k,
    *,
    case=CASES[31],
    samples=None,
    step_scale=1.0,
    check_peaks=True,
    event_states=None,
    drive=1,
):
    """Independent DOP853 integration. Detect the next event without a prescribed phase."""
    law = case.law(k)
    if drive not in (1, 2):
        raise ValueError("Use the first or second forcing harmonic")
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
        b = L @ np.array([np.cos(drive * t), np.sin(drive * t)]) - C @ s[8:] - K @ s[:8]
        b -= vt * shear(s) + vn * ((normal(s) if mode != "open" else 0) - max(law.n0, 0))
        return np.concatenate((s[8:], b)) / case.omega

    def switch(t, s):
        if mode == "elastic":
            # 去掉入粘着时已知的根。At recontact the margin starts linearly,
            # after slip release it grows quadratically because the rates agree.
            if t == left:
                return initial_margin
            return (law.mu * normal(s) - abs(shear(s))) / (t - left) ** multiplicity
        if (mode == "open" and edges) or (mode in sign and modes[-2] == "open"):
            return _normal_event(normal(s), k * (vn @ s[8:]) / case.omega, t - left)
        return normal(s)

    def release(t, s):
        return sign[mode] * law.kx * (vt @ s[8:]) - law.mu * k * (vn @ s[8:])

    def maximum(t, s):
        return vn @ s[8:]

    switch.terminal = release.terminal = True
    release.direction = maximum.direction = -1
    if not np.isfinite(initial).all() or not normal(initial) < 0:
        raise ValueError("Start on a finite open section")
    for _ in range(40 * drive):
        modes.append(mode)
        if mode == "elastic":
            if modes[-2] == "open":
                multiplicity = 1
                initial_margin = (
                    law.mu * k * (vn @ state[8:]) - abs(law.kx * (vt @ state[8:]))
                ) / case.omega
            else:
                multiplicity = 2
                gradient = law.mu * k * vn - sign[modes[-2]] * law.kx * vt
                initial_margin = gradient @ rhs(left, state)[8:] / (2 * case.omega)
            if not initial_margin > 0:
                raise ArithmeticError("Unresolved stick entry in independent replay")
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
            max_step=step_scale * (0.0125 if mode == "open" else 0.002) / drive,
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
        if event_states is not None:
            event_states.append(state.copy())
        if mode == "open":
            speed = law.kx * (vt @ state[8:])
            offset = -law.kx * (vt @ state[:8])
            if abs(speed) < law.mu * k * (vn @ state[8:]):
                mode = "elastic"
            else:
                mode = "positive" if speed > 0 else "negative"
        elif mode == "elastic":
            if not normal(state) > 1e-8:
                raise ArithmeticError("Slip and separation unresolved in independent replay")
            mode = "positive" if shear(state) > 0 else "negative"
        elif len(sol.t_events[1]):
            if not normal(state) > 1e-8:
                raise ArithmeticError("Release and separation unresolved in independent replay")
            offset = shear(state) - law.kx * (vt @ state[:8])
            mode = "elastic"
        else:
            # A terminal event can mask a second root at the same time.
            if not release(left, state) / case.omega > 1e-8:
                raise ArithmeticError("Release and separation unresolved in independent replay")
            mode = "open"
    raise ArithmeticError("Unexpected number of events")


@dataclass(frozen=True)
class Reference:
    events: tuple
    radius: float
    growth: float
    plus_one_distance: float
    closure: float
    phase: float
    fd_radius: float | None
    displacement: np.ndarray
    fd_step: float | None
    fd_change: float | None
    fd_coarse: float | None
    fd_fine: float | None
    flow_error: float
    flow_radius: float
    fd_scheme: str | None
    leading: complex | None = None
    fit_method: str = "lm"
    lm_step: float | None = None
    fit_step: float | None = None


def _fit(cycle, seed):
    return root(cycle.match, seed, method="lm", jac=True, tol=1e-12, options={"maxiter": 120}).x


def _remaining_step(cycle, state):
    """Require a small defect and bound the unscaled Newton update separately."""
    r, jac = cycle.match(state)
    if np.isfinite(jac).all() and np.max(abs(r)) < 1e-11:
        try:
            return float(np.max(abs(np.linalg.solve(jac, r))))
        except np.linalg.LinAlgError:
            pass
    return np.inf


def _fit_double(cycle, seed):
    """Check the remaining Newton update before interpreting a near-neutral 2T orbit.

    这里的位移、速度和相位均已无量纲化。重试从原始 HB 初值开始，
    不沿停滞点的 Newton 方向迭代，以免收敛到重复的单周期解。
    """

    state = _fit(cycle, seed)
    first = _remaining_step(cycle, state)
    if first <= 1e-8:
        return state, "lm", first, first
    state = root(cycle.match, seed, method="hybr", jac=True, tol=1e-12, options={"maxfev": 120}).x
    step = _remaining_step(cycle, state)
    if not step <= 1e-8:
        raise ArithmeticError(f"Unresolved 2T shooting correction: LM {first:.3g}, hybr {step:.3g}")
    return state, "hybr", first, step


def replay(case, k, out, *, difference=False, step_scale=1.0, drive=1):
    """Fit a periodic orbit, then integrate without supplying the switching times.

    HB provides the topology and initial guess only. An admissible shooting
    solution can still differ from the original candidate. Check the match separately.
    """
    law = case.law(k)
    start, modes, seed = _seed(law, case.omega, out.x, out.displacement)
    cycle = _Cycle(law, case.omega, start, modes, drive=drive)
    if drive == 2:
        state, method, first, step = _fit_double(cycle, seed)
    else:
        state = _fit(cycle, seed)
    ref = _verify(
        replace(case, target=k, order=len(out.displacement) - 1),
        cycle,
        state,
        difference,
        step_scale,
    )
    if drive == 2:
        return replace(ref, fit_method=method, lm_step=first, fit_step=step)
    return ref


def recontact(case, k, out, *, difference=False, step_scale=1.0):
    """Try a new time orbit after a closed shooting solution misses recontact.

    自由积分只猜测次序和初值。两档步长必须一致，随后重新求周期解。
    case.target is the stiffness of out. k is the requested time-domain stiffness.
    Never substitute this result for the rejected HB candidate in a coverage count.
    """
    law = case.law(k)
    start, modes, seed = _seed(case.law(case.target), case.omega, out.x, out.displacement)
    old = _Cycle(law, case.omega, start, modes)
    state = _fit(old, seed)
    report = _audit(case, old, state, samples=512)
    if report["gap_peak"] is None or not 1e-8 < report["gap_peak"] < np.inf:
        raise ArithmeticError("No resolved positive peak inside a closed orbit's open interval")

    initial = state[:SIZE]
    _, coarse, times = integrate(initial, start, k, case=case, step_scale=step_scale)
    states = [initial]
    _, fine, edges = integrate(
        initial, start, k, case=case, step_scale=step_scale / 2, event_states=states
    )
    if (
        fine != coarse
        or fine[-1] != "open"
        or fine.count("open") <= modes.count("open")
        or not np.max(abs(np.subtract(times, edges))) < 1e-8
    ):
        raise ArithmeticError("Free integration did not resolve a new contact sequence")
    cycle = _Cycle(law, case.omega, start, fine)
    state = _fit(cycle, np.r_[np.concatenate(states), edges])
    return _verify(
        replace(case, target=k, order=len(out.displacement) - 1),
        cycle,
        state,
        difference,
        step_scale / 2,
    )


def _verify(case, cycle, state, difference, step_scale):
    start, modes, k = cycle.start, cycle.modes, cycle.kn
    check = _audit(case, cycle, state, samples=512, difference=difference)
    if not check["passed"]:
        raise ArithmeticError(check["error"])
    # 从相同截面自由积分，重新检测次序与相位。Fourier coefficients are a separate check.
    n = case.order + 1
    count = max(8192, 32 * n)
    phases = start + tau * np.arange(count) / count
    ports = np.full((count, 2), np.nan)
    end, signs, edges = integrate(
        state[:SIZE],
        start,
        k,
        case=case,
        samples=(phases, ports),
        step_scale=step_scale,
        drive=cycle.drive,
    )
    if signs != modes or not np.isfinite(ports).all():
        raise ArithmeticError("Independent event replay changed the topology or missed samples")
    error = np.max(abs(state[cycle.n :] - edges))
    closure = np.max(abs(end - state[:SIZE]))
    if not (error <= 1e-8 and closure <= 1e-8):
        raise ArithmeticError("Independent event replay failed timing or closure")
    # Remove the artificial phase shift caused by cutting the period in an open gap.
    d = np.fft.rfft(ports, axis=0)[:n] * (2 / count)
    d[0] *= 0.5
    d *= np.exp(-1j * start * np.arange(n))[:, None]
    events = tuple(zip(signs[1:], edges, strict=True))
    return Reference(
        events,
        check["radius"],
        check["growth"],
        check["plus_one_distance"],
        closure,
        error,
        check["fd_radius"],
        d,
        check["fd_step"],
        check["fd_change"],
        check["fd_coarse"],
        check["fd_fine"],
        check["flow_error"],
        check["flow_radius"],
        check["fd_scheme"],
        complex(check["leading_real"], check["leading_imag"]),
    )


def time_maximum(case, k, out, *, dk=1e-3, step_scale=1.0):
    """Use the shortest contact as a local coordinate. Independently require a +1 multiplier.

    高频谐波解只给初值。以最短接触区间的长度为自变量，联立求新的刚度与周期轨道。
    """
    start, modes, seed = _seed(case.law(k), case.omega, out.x, out.displacement)
    initial = _Cycle(case.law(k), case.omega, start, modes)
    cuts = [i for i, m in enumerate(modes) if m == "open"]
    windows = [(initial.n + i, initial.n + j - 1) for i, j in zip(cuts, cuts[1:])]
    left, right = min(windows, key=lambda pair: seed[pair[1]] - seed[pair[0]])
    first = seed[right] - seed[left]

    def point(width):
        return width_point(case, initial, seed, width, (left, right), dk=dk)

    def slope(width):
        return point(width)[2]

    sign = 1 if slope(first) >= 0 else -1
    for fraction in (0.025, 0.05, 0.1, 0.2, 0.35, 0.5):
        other = first * (1 + sign * fraction)
        if slope(other) * sign <= 0:
            break
    else:
        raise ArithmeticError("No nearby change of sign of dk/dwidth")
    width = brentq(slope, *sorted((first, other)), xtol=1e-12)
    cycle, state, derivative = point(width)
    # 用中心解分别校正左右邻点，拒绝跨支或接触次序失效的极值。
    for direction in (-1, 1):
        side, u, gradient = width_point(
            case, cycle, state, width * (1 + direction * 0.001), (left, right), dk=dk
        )
        if not (gradient * direction < 0 and side.kn < cycle.kn):
            raise ArithmeticError("Stationary point is not a local stiffness maximum")
        drift = np.max(abs(u[cycle.n :] - state[cycle.n :]))
        if not (drift < 0.05 * width and _audit(case, side, u, samples=128)["passed"]):
            raise ArithmeticError("Invalid or nonlocal orbit next to the stationary point")
    fine = replace(case, target=cycle.kn, order=len(out.displacement) - 1)
    ref = _verify(fine, cycle, state, False, step_scale)
    if not abs(derivative) < 1e-5 or not ref.plus_one_distance < 1e-6:
        raise ArithmeticError("Unconfirmed stationary point or missing +1 multiplier")
    return cycle.kn, width, derivative, ref
