"""盲测新的频率与预载 / Select targets from harmonic turns, then audit in time."""

import argparse
from dataclasses import replace

import numpy as np

from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_order import _timing
from nhp.fem import ContactHarmonics
from nhp.local import SolverError
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, branch, correct
from research.sparse_solvers.contact_discovery import solve_path, step_row
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_replay import replay, time_maximum
from research.sparse_solvers.contact_survey import intersections, local_arcs, scan, transfer_arcs
from research.sparse_solvers.run import record

FAILURES = (ArithmeticError, ValueError, SolverError, np.linalg.LinAlgError)


def _first_maximum(walk, fraction):
    """Keep both flanks. A failed exit is distinct from a zero intersection count."""
    points = []
    lower = None
    for pt in walk:
        points.append(pt)
        if pt.turn:
            if lower is not None or pt.turn != "max":
                raise ArithmeticError("Unexpected turn in the first local bracket")
            lower = pt.k * (1 - fraction)
        if lower is not None and pt.k < lower:
            return points, lower
    raise ArithmeticError("Incomplete bracket for the first maximum")


def retrace(solver, case, origin, bounds, limit, orders):
    """Trace each requested order from a common H31 crossing beyond earlier folds."""
    lo, _ = bounds
    coarse = replace(case, order=31)
    ramp = list(scan(solver, coarse, (origin, lo), limit))
    (seed,) = intersections(solver, coarse, ramp, lo)
    arcs = []
    for h in orders:
        level = replace(case, order=h)
        d = np.pad(seed.displacement, ((0, h - 31), (0, 0)))
        start = correct(solver, case.law(lo), h, d, omega=case.omega)
        walk = branch(solver, level, lo, start.displacement, bounds=bounds, limit=limit)
        points, _ = _first_maximum(walk, 0.02)
        arcs.append((level, points))
    return arcs


def locate(solver, case, bounds, limit, offsets=(), *, retrace_from=None, restart=159):
    """Follow a rising branch across its first maximum at H95, H127 and H159.

    Offsets are relative to H159. Continue on the descending side before
    counting intersections. Omit offsets to trace the maximum alone, without
    imposing a crossing range for a different set of targets.
    """
    if retrace_from is None:
        points, lower = _first_maximum(scan(solver, case, bounds, limit), 0.001)
        arcs = list(local_arcs(solver, case, points, [127, 159], offset=0.0015, targets=[lower]))
    else:
        # 先沿 H31 弧线跨过加载途中的折返，再从同一个低刚度平衡点逐阶重走。
        # A large shift of the maximum can invalidate every short transfer chart.
        lo, _ = bounds
        if not 0 < retrace_from < lo or restart < 159 or (restart - 159) % 32:
            raise ValueError("Require a lower loading origin and restart order 159+32j")
        arcs = retrace(solver, case, retrace_from, bounds, limit, range(95, restart + 1, 32))
    # Keep targets tied to H159 even if the last independently traced order is higher.
    fine, path = next(pair for pair in arcs if pair[0].order == 159)
    peak = next(p for p in path if p.turn)
    targets = [peak.k * (1 - x) for x in offsets]
    return arcs, fine, peak, targets


def assess(steps, references, policy, *, index, complete):
    """Replay stops on the identical history. Align cyclic schedules, keep absolute phase."""

    def allowed(step):
        return step.reason in ("match", "probe")

    stops = {
        "displacement": next(
            (
                s
                for s in steps
                if s.coefficients is not None and s.coefficients <= policy.displacement_rtol
            ),
            None,
        ),
        "once": next((s for s in steps if allowed(s)), None),
        "twice": next((s for a, s in zip(steps, steps[1:]) if allowed(a) and allowed(s)), None),
        "last": steps[-1] if steps else None,
    }
    own = dict(references).get(index)
    values = {}
    for name, step in stops.items():
        phase = duration = None
        matches = []
        if step is not None and own is not None:
            events = tuple(zip(step.modes, step.starts, strict=True))
            phase, duration = _timing(events, own)
            matches = matching(events, references, policy)
        values[name + "_order"] = step.order if step else None
        values[name + "_phase"] = phase
        values[name + "_duration"] = duration
        values[name + "_matches"] = len(matches)
        values[name + "_match"] = complete and matches == [index]
    return values


def _recheck(case, decisions, policy, difference, *, expected=2):
    """Hold incomplete, ambiguous and repeated trajectories out of every comparison."""
    rows, references = [], []
    for row, steps, out in decisions:
        k, index = row["k"], row["index"]
        item = dict(k=k, index=index, accepted=row["accepted"], error="")
        try:
            if out is None:
                raise ArithmeticError(row["error"] or "No corrected orbit")
            ref = replay(case, k, out, difference=difference)
            item.update(
                radius=ref.radius,
                leading_real=ref.leading.real if ref.leading is not None else None,
                leading_imag=ref.leading.imag if ref.leading is not None else None,
                fd_radius=ref.fd_radius,
                fd_step=ref.fd_step,
                fd_scheme=ref.fd_scheme,
                fd_change=ref.fd_change,
                fd_coarse=ref.fd_coarse,
                fd_fine=ref.fd_fine,
                flow_error=ref.flow_error,
                flow_radius=ref.flow_radius,
                replay_phase=ref.phase,
                closure=ref.closure,
                coefficients=np.linalg.norm(ref.displacement - out.displacement)
                / np.linalg.norm(ref.displacement),
                modes=" ".join(m for m, _ in ref.events),
                starts=" ".join(str(t) for _, t in ref.events),
            )
            references.append((index, ref.events))
        except FAILURES as exc:
            item["error"] = str(exc)
        rows.append(item)

    # 默认检查单峰下的两根。A longer trace may request a different candidate count.
    complete = len(references) == len(decisions) == expected and expected > 0
    for item, (_, steps, _) in zip(rows, decisions, strict=True):
        item.update(assess(steps, references, policy, index=item["index"], complete=complete))
        item["complete"] = complete
        item["matches"] = item["last_matches"]
        item["verified"] = item["accepted"] and not item["error"] and item["last_match"]
    return rows


def matching(events, references, policy):
    """Compare one candidate to all independently replayed orbits at the same k."""
    found = []
    for index, schedule in references:
        phase, duration = _timing(events, schedule)
        if phase <= policy.phase_atol and duration <= policy.duration_rtol:
            found.append(index)
    return found


def _candidates(solver, arcs, targets, first, last, *, extend=False):
    """Share a turn trace, then retry only missing pairs. No time data enter the search.

    已找到的两根不因其他目标升阶而改变。窗口以外、零交点和校正失败分别记录。
    """
    counts, selected = [], {}
    anchor, base = arcs[-1]

    def record(k, h, tip, count, error):
        counts.append(
            dict(
                k=k,
                order=h,
                maximum=tip.k if tip else None,
                fallback=tip.fallback if tip else "",
                count=count,
                error=error,
            )
        )

    def check(level, points, pending):
        tip = next(p for p in points if p.turn)
        for k in tuple(pending):
            if k <= max(points[0].k, points[-1].k):
                record(k, level.order, tip, None, "Target below the return range")
                pending.remove(k)
                continue
            try:
                seeds = intersections(solver, level, points, k)
                record(k, level.order, tip, len(seeds), "")
            except FAILURES as exc:
                seeds = []
                record(k, level.order, tip, None, str(exc))
            if level.order >= first and (len(seeds) == 2 or level.order == last):
                selected[k] = level, seeds
                pending.remove(k)

    def follow(pending, start):
        # Keep the original H159 flanks as a fallback if a later chart fails.
        levels = range(start, last + 1, 32)
        h = start
        try:
            trace = transfer_arcs(solver, anchor, base, levels, targets=pending, extend=extend)
            next(trace)  # H159 already counted
            for h in levels:
                level, points = next(trace)
                if level.order != h:
                    raise ArithmeticError("Missing restart order")
                check(level, points, pending)
                if not pending:
                    break
        except (StopIteration, *FAILURES) as exc:
            # A wide bracket can fail even if a shorter one would work.
            for k in pending:
                record(k, h, None, None, str(exc) or "Missing restart order")
                if len(pending) > 1:
                    follow([k], h)

    pending = list(targets)
    for level, points in arcs:
        check(level, points, pending)
    if pending:
        follow(pending, anchor.order + 32)
    return counts, selected


def validate(
    folder,
    case,
    *,
    bounds=(177.83, 1250.0),
    limit=500,
    offsets=(0.00035, 0.0001, 0.000015),
    probe=47,
    ceiling=511,
    difference=False,
    check_each=True,
    margin_factor=0.0,
    krylov_order=None,
    restart_order=159,
    retry_until=None,
    targets=None,
    stop_duration=0.02,
    extend=False,
    retrace_from=None,
    max_skips=0,
):
    """Fix targets at H159, optionally follow the turn, then restart at the requested order.

    中间某阶无交点时保留零计数。可指定更高的最后搜根阶次，时域峰仍由 H159 初始化。
    Explicit stiffness targets take precedence over offsets and never move with the peak.
    """
    last = restart_order if retry_until is None else retry_until
    if (
        case.order != 95
        or restart_order < 159
        or (restart_order - 159) % 32
        or last < restart_order
        or (last - restart_order) % 32
        or ceiling < last + 64
        or (ceiling - 159) % 32
    ):
        raise ValueError("Use H95, search at 159+32j and allow at least two more orders")
    if targets is None:
        if (
            not offsets
            or len(set(offsets)) != len(offsets)
            or not all(0 < x < 0.001 for x in offsets)
        ):
            raise ValueError("Choose distinct relative offsets in (0,0.001)")
        requests = [(x, None) for x in offsets]
    else:
        targets = tuple(targets)
        if (
            not targets
            or len(set(targets)) != len(targets)
            or not all(0 < k < np.inf for k in targets)
        ):
            raise ValueError("Choose distinct positive finite targets")
        requests = [(None, k) for k in targets]
    if not 0 < stop_duration <= 0.02:
        raise ValueError("Stopping duration tolerance must be in (0, 0.02]")
    policy = AdaptiveContact(
        tuple(range(restart_order, ceiling + 1, 32)),
        probe=probe,
        margin_factor=margin_factor,
        duration_rtol=stop_duration,
        max_skips=max_skips,
    )
    model = chain(4)
    solver = ContactHarmonics(*model)
    try:
        arcs, anchor, peak, generated = locate(
            solver,
            case,
            bounds,
            limit,
            offsets if targets is None else (),
            retrace_from=retrace_from,
            restart=restart_order,
        )
        if targets is None:
            targets = generated
        else:
            offsets = [1 - k / peak.k for k in targets]
    except FAILURES as exc:
        # H159 未夹住时只有相对偏移量。Keep every request, without inventing k.
        write_csv(
            folder / "coverage.csv",
            [
                dict(
                    offset=x,
                    k=k,
                    expected=2,
                    found=None,
                    search_error=str(exc),
                    accepted=0,
                    replayed=0,
                    verified=0,
                )
                for x, k in requests
            ],
        )
        raise
    counts, selected = _candidates(solver, arcs, targets, restart_order, last, extend=extend)
    write_csv(folder / "counts.csv", counts)
    paths, history, decisions = [], [], []
    for k, (fine, seeds) in selected.items():
        active = replace(policy, orders=tuple(range(fine.order, ceiling + 1, 32)))
        for index, seed in enumerate(seeds):
            row, steps, out = solve_path(
                solver,
                model,
                fine,
                k,
                seed,
                active,
                index=index,
                check_each=check_each,
                krylov_order=krylov_order,
            )
            paths.append(row)
            history.extend(dict(k=k, index=index, **step_row(s)) for s in steps)
            write_csv(folder / "steps.csv", history)
            write_csv(folder / "paths.csv", paths)
            print("HB", row, flush=True)
            decisions.append((row, steps, out))

    # 先写完所有频域结论。每个目标独立核验，缺根和缺参照保留在分母中。
    from_time, coverage = [], []
    for offset, k in zip(offsets, targets, strict=True):
        group = [d for d in decisions if d[0]["k"] == k]
        # 停阶可从严，事后验收的 2% 不变。
        fine = selected[k][0] if k in selected else anchor
        rows = _recheck(fine, group, replace(policy, duration_rtol=0.02), difference)
        from_time.extend(rows)
        search = next(c for c in reversed(counts) if c["k"] == k)
        coverage.append(
            dict(
                offset=offset,
                k=k,
                expected=2,
                search_order=search["order"],
                found=search["count"],
                search_error=search["error"],
                accepted=sum(r["accepted"] for r in rows),
                replayed=sum(not r["error"] for r in rows),
                verified=sum(r["verified"] for r in rows),
            )
        )
        write_csv(folder / "coverage.csv", coverage)
        fields = dict.fromkeys(key for r in from_time for key in r)
        write_csv(folder / "audit.csv", [fields | r for r in from_time])
    print("Paired targets", sum(c["verified"] == 2 for c in coverage), "/", len(targets))
    print("Time checks", sum(r["verified"] for r in from_time), "/", 2 * len(targets), flush=True)
    tip = correct(
        solver, anchor.law(peak.k), anchor.order, peak.d, omega=anchor.omega, verify_only=True
    )
    kn, width, slope, ref = time_maximum(anchor, peak.k, tip)
    write_csv(
        folder / "time.csv",
        [
            dict(
                k=kn,
                width=width,
                slope=slope,
                neutral=ref.plus_one_distance,
                phase=ref.phase,
                closure=ref.closure,
            )
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omega", type=float, default=1.4)
    parser.add_argument("--preload", type=float, default=0.15)
    parser.add_argument("--bounds", nargs=2, type=float, default=[177.83, 1250.0])
    parser.add_argument("--step", type=float, default=3e-4)
    parser.add_argument("--limit", type=int, default=500)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offsets", nargs="+", type=float, default=[0.00035, 0.0001, 0.000015])
    group.add_argument(
        "--targets", nargs="+", type=float, help="Keep the same stiffness across runs"
    )
    parser.add_argument("--restart-order", type=int, default=159)
    parser.add_argument(
        "--retrace-from",
        type=float,
        help="Cross earlier turns at H31 and trace each restart order from the lower bound",
    )
    parser.add_argument(
        "--extend", action="store_true", help="Extend a transferred maximum along both flanks"
    )
    parser.add_argument(
        "--retry-until", type=int, help="Recheck missing pairs every 32 orders up to this limit"
    )
    parser.add_argument("--stop-duration", type=float, default=0.02)
    parser.add_argument("--probe", type=int, default=47)
    parser.add_argument(
        "--max-skips", type=int, default=0, help="Reset confirmations after a failed order"
    )
    parser.add_argument(
        "--margin-factor",
        type=float,
        default=0.0,
        help="Compare stationary normal clearance to its change between orders",
    )
    parser.add_argument("--ceiling", type=int, default=511)
    parser.add_argument("--difference", action="store_true")
    parser.add_argument(
        "--krylov-order",
        type=int,
        help="Use Newton–GMRES for enrichment, with low-order LU (0 for none)",
    )
    parser.add_argument(
        "--end-only", action="store_true", help="Defer field and work checks to the final order"
    )
    args = parser.parse_args()
    case = replace(CASES[31], order=95, omega=args.omega, preload=args.preload, step=args.step)
    with record("validation", vars(args)) as folder:
        validate(
            folder,
            case,
            bounds=args.bounds,
            limit=args.limit,
            offsets=args.offsets,
            targets=args.targets,
            restart_order=args.restart_order,
            retrace_from=args.retrace_from,
            extend=args.extend,
            retry_until=args.retry_until,
            stop_duration=args.stop_duration,
            probe=args.probe,
            max_skips=args.max_skips,
            ceiling=args.ceiling,
            difference=args.difference,
            check_each=not args.end_only,
            margin_factor=args.margin_factor,
            krylov_order=args.krylov_order,
        )


if __name__ == "__main__":
    main()
