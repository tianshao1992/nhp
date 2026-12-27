"""Find both sides of a stiffness turn from harmonic states alone."""

import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np

from nhp import HBConfig
from nhp.analysis import AdaptiveContact
from nhp.fem import ContactHarmonics
from nhp.local import SolverError
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, correct, crossing, walk
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_order import _work
from research.sparse_solvers.run import record


def find_pair(solver, targets, order, *, step=1.25e-5, limit=50):
    """Lift one low-order loading path. Interpolate only inside verified brackets.

    低阶刚度同伦只产生一个起点。高阶弧长路径越过折返后再取回程交点。
    """
    base = CASES[31]
    if order < base.order or not targets or not all(0 < k < np.inf for k in targets):
        raise ValueError("Require positive finite targets and order >= 31")
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate stiffness targets")
    d = None
    for k in base.ramp:
        d = correct(solver, base.law(k), base.order, d).displacement
    start = min(targets)
    case = replace(base, order=order, target=start)
    initial = np.pad(d, ((0, order - base.order), (0, 0)))
    first = correct(solver, case.law(start), order, initial)
    left = start, first.displacement
    roots = {k: {} for k in targets}
    roots[start]["out"] = first
    history = []
    for k, d, info in walk(solver, case, *left, limit=limit, step=step):
        side = "out" if k > left[0] else "return"
        history.append(
            dict(k=k, side=side, residual=info.scaled_residual, section=info.constraint_error)
        )
        for target, pair in roots.items():
            out = crossing(solver, case, target, left, (k, d))
            if out is None:
                continue
            if side in pair or (side == "return" and "out" not in pair):
                raise ArithmeticError("Unexpected direction or additional crossing")
            if (
                side == "return"
                and np.max(abs(out.displacement - pair["out"].displacement)) <= 1e-7
            ):
                raise ArithmeticError("Both crossings led to the same root")
            pair[side] = out
        if k <= start:
            if not all(len(pair) == 2 for pair in roots.values()):
                raise ArithmeticError("Did not bracket every target on both sides of this turn")
            return history, roots
        left = k, d
    raise ArithmeticError("Did not return within the arclength budget")


def step_row(step):
    probe = step.probe
    return dict(
        order=step.order,
        modes=" ".join(step.modes),
        starts=" ".join(map(str, step.starts)),
        slip=step.cycle.sliding_fraction,
        normal_margin=step.cycle.normal_margin,
        loss=step.cycle.loss,
        dynamic=step.dynamic,
        peak_change=step.peak,
        loss_change=step.loss,
        coefficients=step.coefficients,
        odd_change=step.odd_change,
        phase=step.phase,
        duration=step.duration,
        reason=step.reason,
        matches=step.matches,
        probe_order=probe.order if probe else None,
        probe_reason=probe.reason if probe else "",
        probe_error=probe.error if probe else None,
        probe_initial=probe.initial_error if probe else None,
        probe_newton=probe.newton_error if probe else None,
        probe_refined=probe.refined_error if probe else None,
        probe_phase=probe.phase if probe else None,
        probe_duration=probe.duration if probe else None,
        probe_odd=probe.odd_change if probe else None,
    )


def solve_path(
    solver,
    model,
    case,
    k,
    seed,
    policy,
    *,
    check_each=True,
    krylov_order=None,
    drive=1,
    predict_order=None,
    **label,
):
    """Only frequency-domain quantities participate in the stopping decision."""
    fe, _, loads = model
    if drive not in (1, 2) or case.order < drive:
        raise ValueError("Include the forcing harmonic in the trial basis")
    excitation = np.zeros((drive + 1, 2), dtype=complex)
    excitation[drive] = [1, -1j]
    cfg = HBConfig(case.order, 4 * (policy.orders[-1] + policy.probe), "analytic")
    law = case.law(k)
    start = perf_counter()
    steps = []
    skipped = []
    out = None
    row = dict(
        k=k,
        **label,
        order=None,
        failed_order=None,
        accepted=False,
        field=None,
        work=None,
        seconds=None,
        error="",
    )

    def verify(solution, cycle):
        power = _work(fe, loads, case.omega, excitation[drive], solution, cycle, drive=drive)
        row.update(
            field=solution.field_residual, work=max(power["work_defect"], power["harmonic_defect"])
        )
        return row["field"] <= 1e-8 and row["work"] <= 1e-8

    try:
        result = policy.solve(
            solver,
            case.omega,
            excitation,
            law,
            cfg,
            initial=seed.displacement,
            predict_order=predict_order,
            on_step=steps.append,
            on_skip=lambda h, reason: skipped.append(f"H{h} {reason}"),
            verify=verify if check_each else None,
            reuse_state=True,
            polish=True,
            krylov_order=krylov_order,
            # A small warm-start residual may still spoil a short event window.
            max_err=1e-10 if krylov_order is None else 5e-14,
            port_atol=2e-10,
        )
        out = result.solution
        valid = steps[-1].reason != "verification" if check_each else verify(out, steps[-1].cycle)
        if not valid:
            row["error"] = "Field or work check failed"
        elif not result.converged:
            row["error"] = "Order budget exhausted"
        else:
            row["accepted"] = True
    except (SolverError, ArithmeticError, np.linalg.LinAlgError) as e:
        row["error"] = str(e)
        done = len(steps) + len(skipped)
        if done < len(policy.orders):
            row["failed_order"] = policy.orders[done]
    if policy.max_skips:
        row["skipped"] = " | ".join(skipped)
    row.update(order=steps[-1].order if steps else None, seconds=perf_counter() - start)
    return row, steps, out


def discover(folder, targets, orders, *, step=1.25e-5):
    """Write all frequency-domain decisions before computing any shooting reference."""
    policy = AdaptiveContact(orders)
    case = replace(CASES[31], order=orders[0])
    model = chain(4)
    solver = ContactHarmonics(*model)
    start = perf_counter()
    arc, seeds = find_pair(solver, targets, orders[0], step=step)
    write_csv(folder / "arc.csv", arc)
    print(f"{len(arc)} arc steps in {perf_counter() - start:.2f} s", flush=True)
    rows, paths = [], []
    for k, pair in seeds.items():
        for side, root in pair.items():
            summary, steps, _ = solve_path(solver, model, case, k, root, policy, side=side)
            rows.extend(
                dict(k=k, side=side, **step_row(s), accepted=summary["accepted"] and s is steps[-1])
                for s in steps
            )
            paths.append(summary)
            write_csv(folder / "paths.csv", paths)
            write_csv(folder / "orders.csv", rows)
            print(summary, flush=True)
    return rows, policy


def _coverage(rows):
    """Matching a reference twice still counts as one orbit."""
    return len({r["reference"] for r in rows if r["accepted"] and r["reference"] is not None})


def audit(rows, policy):
    """After solving, compare to both orbits without assuming the order of the crossings."""
    from research.sparse_solvers.contact_duration import crossings
    from research.sparse_solvers.contact_refinement import _audit, _events, reference_path

    path = reference_path()
    for k in dict.fromkeys(row["k"] for row in rows):
        pair = list(crossings(path, k))
        if len(pair) != 2 or not all(ref["passed"] for ref, _, _ in pair):
            raise ArithmeticError(f"Need two valid shooting references at {k}")
        schedules = [_events(c, u) for _, c, u in pair]
        for row in rows:
            if row["k"] != k:
                continue
            events = tuple(
                zip(row["modes"].split(), map(float, row["starts"].split()), strict=True)
            )
            check = _audit(policy, events, *schedules)
            index = {"expected": 0, "alternate": 1}.get(check["branch_match"])
            ref = pair[index][0] if index is not None else None
            yield dict(
                k=k,
                side=row["side"],
                order=row["order"],
                accepted=row["accepted"],
                reference=index,
                ref_slip_a=pair[0][0]["slip"],
                ref_slip_b=pair[1][0]["slip"],
                ref_radius=ref["radius"] if ref else None,
                slip_error=row["slip"] / ref["slip"] - 1 if ref else None,
                phase_a=check["ref_phase"],
                duration_a=check["ref_duration"],
                phase_b=check["other_phase"],
                duration_b=check["other_duration"],
                match=check["branch_match"] if ref is None else "unique",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", type=float, default=[562.6, 562.62, 562.645])
    parser.add_argument("--orders", nargs="+", type=int, default=list(range(95, 512, 32)))
    parser.add_argument("--step", type=float, default=1.25e-5)
    parser.add_argument("--audit", action="store_true", help="Run shooting after saving HB results")
    args = parser.parse_args()
    with record("contact-discovery", vars(args)) as folder:
        rows, policy = discover(folder, args.targets, args.orders, step=args.step)
        if args.audit:
            checks = list(audit(rows, policy)) if rows else []
            write_csv(folder / "audit.csv", checks)
            for k in args.targets:
                n = _coverage([r for r in checks if r["k"] == k])
                print(f"k={k} recovered {n}/2 reference schedules")


if __name__ == "__main__":
    main()
