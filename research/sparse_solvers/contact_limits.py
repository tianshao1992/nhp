"""A fixed-order fold audit from opposite sides / 双向跟踪同一局部折返。"""

import argparse
from dataclasses import replace

import numpy as np

from nhp.fem import ContactHarmonics
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, branch, correct
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_survey import intersections
from research.sparse_solvers.contact_validation import FAILURES, retrace
from research.sparse_solvers.run import record


def bracket(points, anchor):
    """Require both monotone flanks and a return below the control stiffness."""
    turns = [i for i, p in enumerate(points) if p.turn]
    if len(turns) != 1 or not 0 < turns[0] < len(points) - 1:
        raise ArithmeticError("Need one interior maximum")
    i = turns[0]
    peak = points[i]
    delta = np.diff([p.k for p in points])
    if not (
        points[0].k == anchor
        and points[-1].k <= anchor
        and peak.turn == "max"
        and abs(peak.slope) <= 1e-7
        and (delta[:i] > 0).all()
        and (delta[i:] < 0).all()
        and all(p.slope > 0 for p in points[:i])
        and all(p.slope < 0 for p in points[i + 1 :])
    ):
        raise ArithmeticError("Missing or nonmonotone flank")
    return peak


def compare_arcs(solver, case, arcs, targets, *, keep_failures=False):
    """Count local intersections only after both traversals agree on the fold."""
    if len(arcs) != 2 or not targets or not 0 < min(targets) or not all(np.isfinite(targets)):
        raise ValueError("Need two arcs and finite positive targets")
    anchor = min(targets)
    a, b = [bracket(arc, anchor) for arc in arcs]
    gap = abs(a.k - b.k)
    if gap > 1e-5 or not np.max(abs(a.d - b.d)) < 1e-8:
        raise ArithmeticError("Different local maxima on the two traversals")

    def count(k):
        # Near the peak leave the count unresolved instead of rounding it to zero.
        # 这条保护带只处理重复计算的数值差异，不能界定谐波截断误差。
        if abs(k - a.k) <= max(1e-7, 2 * gap):
            raise ArithmeticError("Target too close to the measured turn")
        left, right = [intersections(solver, case, arc, k) for arc in arcs]
        expected = 2 if k < a.k else 0
        if len(left) != expected or len(right) != expected:
            raise ArithmeticError("Intersection count disagrees with the local bracket")
        diff = [
            np.max(abs(x.displacement - y.displacement))
            for x, y in zip(left, reversed(right), strict=True)
        ]
        if diff and not max(diff) < 1e-8:
            raise ArithmeticError("The traversals do not recover the same roots")
        return dict(
            count=expected,
            mismatch=max(diff, default=None),
            field=max((x.field_residual for x in left + right), default=None),
        )

    rows = []
    for k in targets:
        row = dict(k=k, first=a.k, second=b.k, count=None, mismatch=None, field=None, error="")
        try:
            row.update(count(k))
        except FAILURES as exc:
            if not keep_failures:
                raise
            # A rejected crossing has unknown count. 空值与实测的零个交点分开记录。
            row["error"] = str(exc)
        rows.append(row)
    return rows


def experiment(folder, targets, order=383, step=3e-6, krylov_order=None, crossing_tol=1e-10):
    """Reproduce the high-stiffness window on the four-node chain."""
    if order < 223 or (order - 223) % 32 or not 0 < step < np.inf:
        raise ValueError("Use H223 + 32j and a positive finite step")
    if not 0 < crossing_tol < np.inf or (
        krylov_order is not None and not 0 <= krylov_order < order
    ):
        raise ValueError("Need positive finite tolerance and 0 <= Krylov order < H")
    if not targets or not all(177.83 < k < 6000 for k in targets):
        raise ValueError("Targets must be inside the loading window")
    anchor = min(targets)
    solver = ContactHarmonics(*chain(4))
    case = replace(CASES[31], omega=1.44, preload=0.13, step=3e-4)
    (start,) = retrace(solver, case, 10, (177.83, 6000), 1800, [223])
    seeds = intersections(solver, *start, anchor)
    if len(seeds) != 2:
        raise ArithmeticError("Need two initial crossings at the control stiffness")
    fine = replace(case, order=order)
    arcs = []
    for i, seed in enumerate(seeds):
        d = seed.displacement
        for h in range(223, order + 1, 32):
            d = correct(
                solver,
                case.law(anchor),
                h,
                np.pad(d, ((0, h + 1 - len(d)), (0, 0))),
                omega=case.omega,
                krylov_order=95,
                max_err=5e-14,
            ).displacement
        arc = list(
            branch(solver, fine, anchor, d, bounds=(anchor, 6000), limit=100, step=step / (i + 1))
        )
        peak = bracket(arc, anchor)
        field = correct(solver, case.law(peak.k), order, peak.d, omega=case.omega, verify_only=True)
        print("Peak", i, peak.k, "field", field.field_residual, flush=True)
        write_csv(
            folder / f"arc{i}.csv",
            [
                dict(k=p.k, slope=p.slope, turn=p.turn, residual=p.residual, normal=abs(p.d[1, 1]))
                for p in arc
            ],
        )
        arcs.append(arc)
    final = replace(fine, crossing_krylov=krylov_order, crossing_tol=crossing_tol)
    rows = compare_arcs(solver, final, arcs, targets, keep_failures=True)
    write_csv(folder / "counts.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=383)
    parser.add_argument("--targets", nargs="+", type=float, default=[4453.5, 4454.4, 4454.65])
    parser.add_argument("--step", type=float, default=3e-6)
    parser.add_argument(
        "--krylov-order", type=int, help="Newton-GMRES for final intersections only"
    )
    parser.add_argument("--crossing-tol", type=float, default=1e-10)
    args = parser.parse_args()
    with record("local-fold", vars(args)) as folder:
        for row in experiment(folder, **vars(args)):
            print(row)


if __name__ == "__main__":
    main()
