"""盲测新的频率与预载 / Select targets from harmonic turns, then audit in time."""

import argparse
from dataclasses import replace

import numpy as np

from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_order import _timing
from nhp.fem import ContactHarmonics
from nhp.local import SolverError
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, correct
from research.sparse_solvers.contact_discovery import solve_path, step_row
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_replay import replay, time_maximum
from research.sparse_solvers.contact_survey import intersections, local_arcs, scan
from research.sparse_solvers.run import record

FAILURES = (ArithmeticError, ValueError, SolverError, np.linalg.LinAlgError)


def locate(solver, case, bounds, limit, offsets=()):
    """Follow a rising branch across its first maximum at H95, H127 and H159.

    Offsets are relative to H159. Continue on the descending side before
    counting intersections. Omit offsets to trace the maximum alone, without
    imposing a crossing range for a different set of targets.
    """
    points = []
    lower = None
    for pt in scan(solver, case, bounds, limit):
        points.append(pt)
        if pt.turn:
            if lower is not None or pt.turn != "max":
                raise ArithmeticError("Unexpected turn in the first local bracket")
            lower = pt.k * (1 - 0.001)
        if lower is not None and pt.k < lower:
            break
    else:
        raise ArithmeticError("Incomplete bracket for the first maximum")
    arcs = list(local_arcs(solver, case, points, [127, 159], offset=0.0015, targets=[lower]))
    fine, path = arcs[-1]
    peak = next(p for p in path if p.turn)
    targets = [peak.k * (1 - x) for x in offsets]
    if targets and min(targets) <= max(max(p[-1].k, p[0].k) for _, p in arcs):
        raise ArithmeticError("Target below the return range")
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


def _recheck(case, decisions, policy, difference):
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
                fd_radius=ref.fd_radius,
                fd_step=ref.fd_step,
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

    # locate brackets one strict local maximum with both ends below the target.
    complete = len(references) == len(decisions) == 2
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
):
    """Validate every candidate from the final search order, including budget exhaustion."""
    if case.order != 95 or ceiling < 223 or (ceiling - 159) % 32:
        raise ValueError("Use H95 for discovery and a ceiling of 159+32j with j>=2")
    if not offsets or len(set(offsets)) != len(offsets) or not all(0 < x < 0.001 for x in offsets):
        raise ValueError("Choose distinct relative offsets in (0,0.001)")
    policy = AdaptiveContact(
        tuple(range(159, ceiling + 1, 32)), probe=probe, margin_factor=margin_factor
    )
    model = chain(4)
    solver = ContactHarmonics(*model)
    try:
        arcs, fine, peak, targets = locate(solver, case, bounds, limit, offsets)
    except FAILURES as exc:
        # H159 未夹住时只有相对偏移量。Keep every request, without inventing k.
        write_csv(
            folder / "coverage.csv",
            [
                dict(
                    offset=x,
                    k=None,
                    expected=2,
                    found=None,
                    search_error=str(exc),
                    accepted=0,
                    replayed=0,
                    verified=0,
                )
                for x in offsets
            ],
        )
        raise
    counts, paths, history, decisions = [], [], [], []
    for k in targets:
        for level, points in arcs:
            tip = next(p for p in points if p.turn)
            try:
                seeds = intersections(solver, level, points, k)
                count, error = len(seeds), ""
            except FAILURES as exc:
                seeds, count, error = [], None, str(exc)
            counts.append(dict(k=k, order=level.order, maximum=tip.k, count=count, error=error))
        write_csv(folder / "counts.csv", counts)
        for index, seed in enumerate(seeds):
            row, steps, out = solve_path(
                solver,
                model,
                fine,
                k,
                seed,
                policy,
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
        rows = _recheck(fine, group, policy, difference)
        from_time.extend(rows)
        search = next(c for c in counts if c["k"] == k and c["order"] == fine.order)
        coverage.append(
            dict(
                offset=offset,
                k=k,
                expected=2,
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
    tip = correct(solver, fine.law(peak.k), fine.order, peak.d, omega=fine.omega, verify_only=True)
    kn, width, slope, ref = time_maximum(fine, peak.k, tip)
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
    parser.add_argument("--offsets", nargs="+", type=float, default=[0.00035, 0.0001, 0.000015])
    parser.add_argument("--probe", type=int, default=47)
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
            probe=args.probe,
            ceiling=args.ceiling,
            difference=args.difference,
            check_each=not args.end_only,
            margin_factor=args.margin_factor,
            krylov_order=args.krylov_order,
        )


if __name__ == "__main__":
    main()
