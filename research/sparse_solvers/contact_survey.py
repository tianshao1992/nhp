"""从加载起点搜索刚度折返 / Survey a connected branch before choosing validation targets."""

import argparse
from dataclasses import replace

import numpy as np

from nhp.analysis.contact_cycle import _inspect
from nhp.fem import ContactHarmonics
from nhp.local import SolverError
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import (
    CASES,
    branch,
    correct,
    crossing,
    extend_flanks,
    maximum_sensitivity,
    transfer_maximum,
)
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.run import record


def start(solver, case, k):
    """Load from the linear solution. Never prescribe a turn, number of impacts or return point."""
    base = CASES[31]
    if case.order < base.order or not 0 < k < np.inf:
        raise ValueError("Require positive stiffness and a starting order of at least 31")
    d = None
    for kn in [*(v for v in base.ramp if v < k), k]:
        d = correct(solver, case.law(kn), base.order, d, omega=case.omega).displacement
    seed = np.pad(d, ((0, case.order - base.order), (0, 0)))
    return correct(solver, case.law(k), case.order, seed, omega=case.omega).displacement


def intersections(solver, case, points, target):
    """One local correction per bracket. Keep rejected duplicates visible.

    搜索范围是已跟踪的弧段。起点单列，后续半开区间只计入终点。
    """
    if not points or not 0 < target < np.inf:
        raise ValueError("Need a nonempty trace and a positive finite target")
    roots = []
    if points[0].k == target:
        roots.append(
            correct(
                solver,
                case.law(target),
                case.order,
                points[0].d,
                omega=case.omega,
                verify_only=True,
            )
        )
    for left, right in zip(points, points[1:]):
        out = crossing(solver, case, target, (left.k, left.d), (right.k, right.d))
        if out is None:
            continue
        if any(np.max(abs(out.displacement - other.displacement)) <= 1e-7 for other in roots):
            raise ArithmeticError("Distinct brackets led to unresolved or repeated roots")
        roots.append(out)
    for out in roots:
        if not out.field_residual <= 1e-8:
            raise ArithmeticError(
                f"Fixed-stiffness field check failed at k={target}: {out.field_residual:.6g}"
            )
    return roots


def scan(solver, case, bounds, limit=400):
    """An arclength trace includes the first point beyond a stiffness bound."""
    lo, _ = bounds
    d = start(solver, case, lo)
    yield from branch(solver, case, lo, d, bounds=bounds, limit=limit)


def local_arcs(solver, case, points, orders, *, offset=5e-4, step=5e-5, limit=50, targets=()):
    """Rebalance below the first maximum and locate the nearby turn at each order.

    取首个极大值前的锚点。每阶都重解锚点并跟踪到切线变号。
    Loss of an anchor or a sign change is a failed experiment, not proof of no turn.
    """
    peak = next((i for i, p in enumerate(points) if p.turn), None)
    if peak is None or points[peak].turn != "max" or not 0 < offset < 1:
        raise ValueError("Need a first maximum and a relative offset in (0, 1)")
    base = points[peak]
    k = base.k * (1 - offset)
    bounds = k, base.k * (1 + 2 * offset)
    if k <= points[0].k:
        raise ValueError("Anchor falls outside the traced interval")
    if any(not k < target < bounds[1] for target in targets):
        raise ValueError("Local targets must lie inside the new stiffness window")
    (out,) = intersections(solver, case, points[: peak + 1], k)
    d = out.displacement
    yield case, points
    for h in orders:
        if h <= len(d) - 1:
            raise ValueError("Orders must be strictly increasing")
        fine = replace(case, order=h)
        seed = np.pad(d, ((0, h + 1 - len(d)), (0, 0)))
        d = correct(solver, case.law(k), h, seed, omega=case.omega).displacement
        local = []
        turned = False
        for pt in branch(solver, fine, k, d, bounds=bounds, limit=limit, step=step):
            local.append(pt)
            if pt.turn == "min":
                raise ArithmeticError(f"Additional turn inside the local window at H{h}")
            turned |= pt.turn == "max"
            if turned and (not targets or pt.k < min(targets)):
                yield fine, local
                break
        else:
            raise ArithmeticError(f"No maximum bracketed near the anchor at H{h}")


def transfer_arcs(
    solver, case, points, orders, *, targets=(), width=1.25e-5, fallback=True, extend=False
):
    """Carry the maximum between orders even if a particular target disappears.

    两侧都低于目标才允许数交点。范围过宽时缩短截面，过窄时加宽。
    With extend=True, try continuing a narrow chart before re-solving wider sections.
    If the chart fails, try a fresh trace from the original rising branch.
    The replacement maximum carries the transfer error. No branch is invented
    when both methods fail. Set fallback=False to test the transfer alone.
    """
    peak = next((p for p in points if p.turn), None)
    if peak is None or peak.turn != "max" or not 0 < width < np.inf:
        raise ValueError("Need a first maximum and a positive half-width")
    if targets and not min(targets) > max(points[0].k, points[-1].k):
        raise ValueError("The initial arc must cover both sides of the targets")
    offset = min(0.0015, 0.8 * (1 - points[0].k / peak.k))
    yield case, points
    for h in orders:
        if h <= len(peak.d) - 1:
            raise ValueError("Orders must be strictly increasing")
        fine = replace(case, order=h)
        try_extension = extend
        for factor in (1, 0.5, 2, 0.25, 4):
            try:
                arc = transfer_maximum(solver, fine, peak, width=factor * width)
                if try_extension and targets and min(targets) <= max(arc[0].k, arc[-1].k):
                    # 一阶只扩一次。On failure discard partial flanks and retry the original chart search.
                    try_extension = False
                    arc = extend_flanks(solver, fine, arc, min(targets))
            except (ValueError, ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
                continue
            if targets and min(targets) <= max(arc[0].k, arc[-1].k):
                reason = "Target outside the two corrected flanks"
                continue
            break
        else:
            if not fallback or offset <= 0:
                raise ArithmeticError(f"Unresolved transfer at H{h}: {reason}")
            try:
                _, (_, arc) = local_arcs(solver, case, points, [h], offset=offset, targets=targets)
            except (ArithmeticError, ValueError, SolverError, np.linalg.LinAlgError) as exc:
                raise ArithmeticError(
                    f"Unresolved transfer at H{h}: {reason}. Anchor: {exc}"
                ) from exc
            i = next(i for i, p in enumerate(arc) if p.turn)
            arc[i] = replace(arc[i], fallback=reason)
        peak = next(p for p in arc if p.turn)
        yield fine, arc


def follow_maximum(solver, case, points, orders, **options):
    """Keep only the first maximum at each order."""
    for fine, path in local_arcs(solver, case, points, orders, **options):
        yield fine.order, next(p for p in path if p.turn == "max")


def describe(case, pt):
    cycle, events = _inspect(case.law(pt.k), pt.d)
    return dict(
        order=len(pt.d) - 1,
        k=pt.k,
        slope=pt.slope,
        residual=pt.residual,
        turn=pt.turn,
        fallback=pt.fallback,
        modes=" ".join(m for m, _ in events),
        slip=cycle.sliding_fraction,
        loss=cycle.loss,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omega", type=float, default=1.4)
    parser.add_argument("--preload", type=float, default=0.15)
    parser.add_argument("--bounds", nargs=2, type=float, default=[316.23, 950.0])
    parser.add_argument("--step", type=float, default=3e-4)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--orders", nargs="+", type=int, default=[95])
    parser.add_argument(
        "--gradient", action="store_true", help="Compute local log gradients of the first maximum"
    )
    parser.add_argument(
        "--transfer", action="store_true", help="Predict from the last maximum and tangent"
    )
    parser.add_argument("--targets", nargs="*", type=float, default=[])
    parser.add_argument(
        "--local-targets",
        nargs="+",
        type=float,
        default=[],
        help="Recheck roots near the first maximum at every order",
    )
    parser.add_argument(
        "--time-turn", action="store_true", help="Verify a first maximum by shooting"
    )
    args = parser.parse_args()
    lo, hi = args.bounds
    if not 0 < lo < hi < np.inf or any(not lo <= k <= hi for k in args.targets):
        parser.error("Choose a positive stiffness window containing the targets")
    case = replace(
        CASES[31], omega=args.omega, preload=args.preload, step=args.step, order=args.orders[0]
    )
    solver = ContactHarmonics(*chain(4))
    with record("survey", vars(args)) as folder:
        points, rows, roots, turns = [], [], [], []
        for pt in scan(solver, case, args.bounds, args.limit):
            points.append(pt)
            rows.append(describe(case, pt))
            write_csv(folder / "arc.csv", rows)
        for k in args.targets:
            found = intersections(solver, case, points, k)
            print(k, len(found), "distinct fixed-order candidates")
            roots.append(
                dict(
                    k=k,
                    count=len(found),
                    largest_field=max((x.field_residual for x in found), default=None),
                )
            )
            write_csv(folder / "counts.csv", roots)
        if len(args.orders) > 1 or args.time_turn or args.local_targets or args.gradient:
            local = []
            follow = transfer_arcs if args.transfer else local_arcs
            for fine, path in follow(
                solver, case, points, args.orders[1:], targets=args.local_targets
            ):
                pt = next(p for p in path if p.turn == "max")
                turns.append(describe(fine, pt))
                if args.gradient:
                    slopes = maximum_sensitivity(solver, fine, pt)
                    turns[-1].update({f"dlogk_dlog_{p}": g for p, g in slopes.items()})
                print(turns[-1])
                write_csv(folder / "turns.csv", turns)
                for k in args.local_targets:
                    found = intersections(solver, fine, path, k)
                    local.append(
                        dict(
                            order=fine.order,
                            k=k,
                            count=len(found),
                            largest_field=max((x.field_residual for x in found), default=None),
                        )
                    )
                    write_csv(folder / "local.csv", local)
                    print(local[-1])
        if args.time_turn:
            from research.sparse_solvers.contact_replay import time_maximum

            peak = next(p for p in points if p.turn)
            out = correct(
                solver, case.law(peak.k), case.order, peak.d, omega=case.omega, verify_only=True
            )
            kn, width, slope, ref = time_maximum(case, peak.k, out)
            write_csv(
                folder / "time.csv",
                [
                    dict(
                        k=kn,
                        width=width,
                        slope=slope,
                        radius=ref.radius,
                        neutral=ref.plus_one_distance,
                        phase=ref.phase,
                        closure=ref.closure,
                    )
                ],
            )
            print("Shooting maximum", kn, "distance to +1", ref.plus_one_distance)


if __name__ == "__main__":
    main()
