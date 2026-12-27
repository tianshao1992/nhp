"""One connected trace, several coexisting orbits / 多次折返、失稳与两周期解。"""

import argparse
from dataclasses import replace
from math import tau
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_order import _rotations, _timing
from nhp.fem import ContactHarmonics
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES
from research.sparse_solvers.contact_discovery import solve_path
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_replay import _fit, integrate, replay
from research.sparse_solvers.contact_shooting import SIZE, _audit, _Cycle, _seed
from research.sparse_solvers.contact_survey import intersections, scan
from research.sparse_solvers.contact_validation import _recheck
from research.sparse_solvers.run import record


def stability_crossing(sample, points, interval, index):
    """Refine a change in spectral radius, never crossing a fold in the seed trace.

    index 按固定刚度与初始弧线相交的顺序。只定位一次过单位圆，不判定分岔类型。
    """
    lo, hi = interval
    if not (0 < lo < hi < np.inf and index >= 0):
        raise ValueError("Require an increasing interval and a nonnegative branch index")
    if not points or any(
        lo <= p.k <= hi for p in points if p.turn or p is points[0] or p is points[-1]
    ):
        raise ValueError("Root count may change at a turn or endpoint")
    initial = sample(lo)
    if index >= len(initial):
        raise ValueError("Missing branch in stability interval")
    modes = initial[index].get("modes", "").split()

    def distance(k):
        rows = sample(k)
        if len(rows) != len(initial) or not all(row["verified"] for row in rows):
            raise ArithmeticError("Unverified family in stability interval")
        row = rows[index]
        if not modes or next(_rotations(modes, row["modes"].split()), None) is None:
            raise ArithmeticError("Event sequence changed during stability search")
        return row["radius"] - 1

    if not distance(lo) * distance(hi) < 0:
        raise ValueError("Need opposite signs of the stability margin")
    k = brentq(distance, lo, hi, xtol=1e-8)
    if not abs(distance(k)) < 1e-7:
        raise ArithmeticError("Discontinuous or unresolved stability change")
    # 谱半径残差不能识别换支。Verify both signs and nearest Fourier states locally.
    center = sample(k)[index]
    delta = min(0.01, (k - lo) / 2, (hi - k) / 2)
    for x, side in ((k - delta, lo), (k + delta, hi)):
        margin = distance(side)
        distance(x)
        rows = sample(x)
        if not all(
            (rows[index][key] - 1) * margin > 0 for key in ("radius", "flow_radius", "fd_radius")
        ):
            raise ArithmeticError("Inconsistent stability signs next to the crossing")
        d = [np.linalg.norm(row["shape"] - center["shape"]) for row in rows]
        nearest = min((v for i, v in enumerate(d) if i != index), default=np.inf)
        if not d[index] < min(0.01 * np.linalg.norm(center["shape"]), nearest):
            raise ArithmeticError("Branch identity changed next to the crossing")
    return {key: value for key, value in center.items() if key != "shape"}


def alternating_seed(case, k, orbit, *, limit=500, perturbation=1e-4, step_scale=1.0):
    """Perturb a negative real mode, then wait for distinct alternating section states.

    采样截面必须在开离段内部，才能只用位移和速度启动下一周期。
    """
    if not 0 < perturbation < np.inf or limit < 6:
        raise ValueError("Require a positive perturbation and at least six periods")
    law = case.law(k)
    start, modes, guess = _seed(law, case.omega, orbit.x, orbit.displacement)
    cycle = _Cycle(law, case.omega, start, modes)
    u = _fit(cycle, guess)
    if not _audit(case, cycle, u, samples=512)["passed"]:
        raise ArithmeticError("Invalid periodic seed before perturbation")
    values, vectors = np.linalg.eig(cycle.flow(u))
    j = np.argmax(abs(values))
    if not (abs(values[j].imag) < 1e-8 and values[j].real < -1):
        raise ArithmeticError("Need a dominant negative multiplier below -1")
    state = u[:SIZE] + perturbation * vectors[:, j].real
    last = None
    history = []
    for i in range(1, limit + 1):
        end, signs, _ = integrate(state, start, k, case=case, step_scale=step_scale)
        if signs[-1] != "open" or not cycle.normal[:8] @ end[:8] + law.n0 < 0:
            raise ArithmeticError("Section left the open interval")
        one = np.linalg.norm(end - state)
        two = None if last is None else np.linalg.norm(end - last)
        history.append(dict(period=i, one=one, two=two))
        if i > 5 and two < 1e-10:
            if not one > 1e-6:
                raise ArithmeticError("A repeated single period is not an alternating orbit")
            return start, end, history
        last, state = state, end
    raise ArithmeticError("No alternating section states within the period budget")


def doubled_seed(case, k, start, state, *, step_scale=1.0):
    """Sample one 2T cycle. At half the base frequency the input has harmonic index 2."""
    half = replace(case, omega=case.omega / 2)
    origin = start / 2
    n = max(8192, 32 * (case.order + 1))
    phases = origin + tau * np.arange(n) / n
    ports = np.full((n, 2), np.nan)
    end, signs, _ = integrate(
        state, origin, k, case=half, samples=(phases, ports), drive=2, step_scale=step_scale
    )
    if (
        signs[-1] != "open"
        or not np.isfinite(ports).all()
        or not np.linalg.norm(end - state) < 1e-8
    ):
        raise ArithmeticError("Two-period seed failed independent closure")
    d = np.fft.rfft(ports, axis=0)[: case.order + 1] * (2 / n)
    d[0] *= 0.5
    return d * np.exp(-1j * origin * np.arange(len(d)))[:, None]


def doubled_orbit(solver, model, case, k, seed, policy, *, step_scale=1.0):
    """Rebalance at ω/2, reject a repeated T solution and check a full 2T return map."""
    half = replace(case, omega=case.omega / 2)
    if len(seed) <= case.order or policy.orders[0] != case.order:
        raise ValueError("Inconsistent harmonic order of the 2T seed")

    def solve(active):
        h = active.orders[0]
        initial = SimpleNamespace(displacement=seed[: h + 1])
        return solve_path(
            solver, model, replace(half, order=h), k, initial, active, drive=2, krylov_order=15
        )

    row, steps, out = solve(policy)
    retry = ""
    # Reuse more of the last accepted spectrum only after a correction fails.
    # 仅在已有更高阶种子时重试一次，保留原失败记录，不放宽验收标准。
    if row["failed_order"] and len(policy.orders) >= 5 and len(seed) > policy.orders[2]:
        retry = f"H{row['failed_order']} {row['error']}"
        row, steps, out = solve(replace(policy, orders=policy.orders[2:]))
    if not row["accepted"]:
        raise ArithmeticError(row["error"])
    odd = np.linalg.norm(out.displacement[1::2])
    if not odd > 1e-6:
        raise ArithmeticError("No resolved odd harmonics in the proposed 2T solution")
    previous = seed[1 : case.order + 1 : 2]
    current = out.displacement[1 : case.order + 1 : 2]
    # Shifting by one drive period reverses all odd coefficients together.
    change = min(np.linalg.norm(current - sign * previous) for sign in (-1, 1))
    if not change < 0.5 * np.linalg.norm(previous):
        raise ArithmeticError("Unresolved change of alternating branch, reduce the step")
    events = tuple(zip(steps[-1].modes, steps[-1].starts, strict=True))
    check = check_double(half, k, out, events, step_scale=step_scale, phase_atol=policy.phase_atol)
    if not check["verified"]:
        raise ArithmeticError("Time replay did not confirm the alternating response")
    row.update(retry=retry, change=change / np.linalg.norm(previous), **check)
    return row, out


def check_double(half, k, out, events, *, step_scale=1.0, phase_atol=1e-3):
    """Check a 2T candidate at fixed k. Retain the error even when the check fails."""
    odd = np.linalg.norm(out.displacement[1::2])
    if not odd > 1e-6:
        raise ArithmeticError("No resolved odd harmonics in the proposed 2T solution")
    ref = replay(half, k, out, difference=True, drive=2, step_scale=step_scale)
    phase, duration = _timing(events, ref.events)
    error = np.linalg.norm(out.displacement - ref.displacement)
    # 奇次分量本身也要能和重积分区分开，防止退回单周期解。
    verified = phase <= phase_atol and duration <= 0.02 and error < 0.01 * odd
    radii = np.array([ref.radius, ref.flow_radius, ref.fd_radius])
    # A small absolute difference can span 1. 谱半径跨过 1 时保留未判定。
    stability = "unresolved"
    if verified and (radii < 1).all():
        stability = "stable"
    elif verified and (radii > 1).all():
        stability = "unstable"
    return dict(
        verified=verified,
        fit_method=ref.fit_method,
        lm_step=ref.lm_step,
        fit_step=ref.fit_step,
        odd=odd,
        error_over_odd=error / odd,
        radius=ref.radius,
        flow_radius=ref.flow_radius,
        fd_radius=ref.fd_radius,
        stability=stability,
        phase=phase,
        duration=duration,
        closure=ref.closure,
        flow_error=ref.flow_error,
    )


def experiment(
    folder, case, bounds, targets, *, limit, interval=None, index=2, double=(), double_policy=None
):
    """Keep all intersections in trace order, independent of amplitude and stability."""
    model = chain(4)
    solver = ContactHarmonics(*model)
    pts = list(scan(solver, case, bounds, limit))
    write_csv(
        folder / "arc.csv",
        [
            dict(k=p.k, turn=p.turn, slope=p.slope, residual=p.residual, amplitude=abs(p.d[1, 1]))
            for p in pts
        ],
    )
    policy = AdaptiveContact(
        tuple(range(case.order, case.order + 513, 32)),
        probe=47,
        margin_factor=1,
        duration_rtol=0.01,
    )
    checked = {}
    counts, rows = [], []
    initial = None

    def sample(k):
        nonlocal initial
        if k not in checked:
            seeds = intersections(solver, case, pts, k)
            counts.append(dict(k=k, found=len(seeds)))
            write_csv(folder / "counts.csv", counts)
            decisions = [
                solve_path(solver, model, case, k, s, policy, krylov_order=15, index=i)
                for i, s in enumerate(seeds)
            ]
            verified = _recheck(
                case, decisions, replace(policy, duration_rtol=0.02), True, expected=len(seeds)
            )
            for (row, _, out), check in zip(decisions, verified, strict=True):
                check["search_error"] = row.pop("error")
                check.update(
                    row, amplitude=abs(out.displacement[1, 1]) if out is not None else None
                )
            rows.extend(verified)
            fields = dict.fromkeys(key for row in rows for key in row)
            write_csv(folder / "audit.csv", [fields | row for row in rows])
            checked[k] = [
                dict(check, shape=out.displacement[: case.order + 1] if out is not None else None)
                for check, (_, _, out) in zip(verified, decisions, strict=True)
            ]
            if (
                double
                and k == double[0]
                and 0 <= index < len(seeds)
                and verified[index]["verified"]
            ):
                initial = decisions[index][2]
        return checked[k]

    for k in targets:
        group = sample(k)
        print(
            k, len(group), "candidates,", sum(r["verified"] for r in group), "verified", flush=True
        )
    if interval is not None:
        row = stability_crossing(sample, pts, interval, index)
        write_csv(folder / "crossing.csv", [row])
        print("Unit circle", row["k"], row["leading_real"], row["leading_imag"], flush=True)
    if double:
        sample(double[0])
        if initial is None:
            raise ArithmeticError("Missing verified single-period seed")
        phase, state, history = alternating_seed(case, double[0], initial)
        write_csv(folder / "transient.csv", history)
        if double_policy is not None:
            policy = double_policy
            case = replace(case, order=policy.orders[0])
        seed = doubled_seed(case, double[0], phase, state)
        doubled = []
        for k in double:
            row, out = doubled_orbit(solver, model, case, k, seed, policy)
            seed = out.displacement
            doubled.append(row)
            write_csv(folder / "double.csv", doubled)
            print("2T", k, row["radius"], flush=True)
        return seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=31)
    parser.add_argument("--step", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=1600)
    parser.add_argument("--omega", type=float, default=1.44)
    parser.add_argument("--preload", type=float, default=0.13)
    parser.add_argument("--bounds", type=float, nargs=2, default=(10, 65))
    parser.add_argument("--targets", type=float, nargs="+", default=(34, 40, 44, 46, 50, 60))
    parser.add_argument("--index", type=int, default=2)
    parser.add_argument("--interval", type=float, nargs=2)
    parser.add_argument("--double", type=float, nargs="+", default=[])
    args = parser.parse_args()
    case = replace(
        CASES[31], omega=args.omega, preload=args.preload, order=args.order, step=args.step
    )
    with record("contact-family", vars(args)) as folder:
        experiment(
            folder,
            case,
            args.bounds,
            args.targets,
            limit=args.limit,
            interval=args.interval,
            index=args.index,
            double=args.double,
        )


if __name__ == "__main__":
    main()
