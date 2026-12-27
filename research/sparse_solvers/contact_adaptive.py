"""Compare period-doubling order choices before generating a separate time reference."""

import argparse
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import numpy as np

from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_order import _align_period, _timing
from nhp.fem import ContactHarmonics
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_alternating import flip
from research.sparse_solvers.contact_amplitude import RAMP, predict, section
from research.sparse_solvers.contact_branch import CASES, forcing
from research.sparse_solvers.contact_discovery import solve_path, step_row
from research.sparse_solvers.contact_family import experiment
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_survey import intersections, scan
from research.sparse_solvers.contact_validation import FAILURES
from research.sparse_solvers.run import record

ORDERS = (479, 543, 607, *range(735, 1632, 128))
TARGETS = (
    45.65675,
    45.65665,
    45.65660,
    45.65658,
    45.656565,
    45.65656,
    45.656555,
    45.65655,
    45.656548,
    45.656546,
)
EXTRA = (45.65670, 45.656575, 45.656552, 45.656547, 45.6565452)
METHODS = ("plain", "probe", "section", "odd", "wide")


def _save(path, rows):
    columns = dict.fromkeys(key for r in rows for key in r)
    write_csv(path, [columns | r for r in rows])


def wide_orders(h):
    """Three steps double the number of retained rows. Keep the upper order odd."""
    return tuple(2 * round((h + 1) * 2 ** (j / 3) / 2) - 1 for j in range(5))


def frequency_paths(folder, case, seed, groups, *, section_krylov_order=None, retry_seed=False):
    """Freeze every HB decision first. Share the two amplitude sections at each H."""
    model = chain(4)
    solver = ContactHarmonics(*model)
    half = replace(case, order=ORDERS[0], omega=case.omega / 2)
    load, cfg = forcing(half.order, drive=2)
    policy = AdaptiveContact(ORDERS, probe=47, margin_factor=1, duration_rtol=0.01)
    weak = replace(policy, odd_rtol=0.01, odd_atol=1e-6)
    sections, history, decisions = [], [], []

    @cache
    def brackets(h):
        ends = []
        k, d = RAMP[-1], np.pad(seed, ((0, h + 1 - len(seed)), (0, 0)))
        for a in (1.05e-4, 5e-6):
            try:
                k, d = section(
                    solver, replace(half, order=h), k, d, a, krylov_order=section_krylov_order
                )
            except FAILURES as exc:
                sections.append(dict(order=h, amplitude=a, k=None, error=str(exc)))
                write_csv(folder / "sections.csv", sections)
                return str(exc)
            ends.append((k, d))
            sections.append(dict(order=h, amplitude=a, k=k, error=""))
            write_csv(folder / "sections.csv", sections)
        return ends

    def initial_at(h):
        ends = brackets(h)
        if isinstance(ends, str):
            raise ArithmeticError(ends)
        try:
            return predict(target, *ends)
        except ValueError as exc:
            raise ArithmeticError(str(exc)) from exc

    if len(seed) != ORDERS[0] + 1:
        raise ValueError("Expected the complete H479 starting spectrum")
    for group, targets in groups.items():
        last = seed
        for target in targets:
            try:
                first = solver.solve(
                    half.omega,
                    load,
                    case.law(target),
                    cfg,
                    initial=last,
                    krylov_order=15,
                    max_err=5e-14,
                    port_atol=2e-10,
                )
                last = first.displacement
                failure = ""
            except FAILURES as exc:
                failure = str(exc)
            # 只有幅值方法可以重新构造首阶初值。拒绝外推，不改变对照组的加载历史。
            seed_error = failure
            if failure and retry_seed:
                try:
                    first = SimpleNamespace(displacement=initial_at(half.order))
                    failure = ""
                except FAILURES as exc:
                    failure = str(exc)
            for method in METHODS:
                error = seed_error if method in ("plain", "probe") else failure
                row = dict(
                    k=target,
                    group=group,
                    method=method,
                    order=None,
                    accepted=False,
                    error=error,
                    seed_error=seed_error,
                )
                if not error:
                    if method == "wide":
                        # 复用刚通过的奇次检查结果，另起一段大跨度升阶，重新累计确认。
                        if not decisions[-1][0]["accepted"]:
                            row.update(error="No accepted odd-scale candidate")
                            decisions.append((row, None, None))
                            continue
                        active = replace(weak, orders=wide_orders(decisions[-1][0]["order"]))
                        initial = decisions[-1][2]
                    else:
                        active = weak if method == "odd" else policy
                        if method == "plain":
                            active = replace(active, probe=0)
                        initial = first
                    row, steps, out = solve_path(
                        solver,
                        model,
                        replace(half, order=active.orders[0]),
                        target,
                        initial,
                        active,
                        drive=2,
                        krylov_order=15,
                        group=group,
                        method=method,
                        seed_error=seed_error,
                        predict_order=initial_at if method in ("section", "odd") else None,
                    )
                    history.extend(dict(k=target, method=method, **step_row(s)) for s in steps)
                    write_csv(folder / "steps.csv", history)
                    row.update(solves=len(steps), probes=sum(s.probe is not None for s in steps))
                    decisions.append((row, steps[-1] if steps else None, out))
                else:
                    decisions.append((row, None, None))
            _save(folder / "paths.csv", [r for r, _, _ in decisions])
            print("HB", target, [r["order"] for r, _, _ in decisions[-len(METHODS) :]], flush=True)
    return decisions


def compare(step, out, refs):
    """Keep both time fits and check the worse error. Align the T shift only."""
    d = out.displacement
    n = len(d)
    odd = np.linalg.norm(d[1::2])
    if not odd > 1e-6 or len(refs) != 2 or any(len(r.displacement) < n for r in refs):
        raise ArithmeticError("Unresolved odd signal or incomplete time reference")
    events = tuple(zip(step.modes, step.starts, strict=True))
    phase = duration = error = 0.0
    for ref in refs:
        other, switches = _align_period(d, ref.displacement[:n], ref.events)
        dt, width = _timing(events, switches)
        phase, duration = max(phase, dt), max(duration, width)
        difference = np.linalg.norm(d - other) / odd
        if not np.isfinite(difference):
            raise ArithmeticError("Nonfinite spectral comparison")
        error = max(error, difference)
    radii = np.array([(r.radius, r.flow_radius, r.fd_radius) for r in refs])
    passed = phase <= 1e-3 and duration <= 0.02 and error < 0.01
    stability = "unresolved"
    if passed and (radii < 1).all():
        stability = "stable"
    if passed and (radii > 1).all():
        stability = "unstable"
    return dict(
        verified=passed,
        stability=stability,
        odd=odd,
        error_over_odd=error,
        phase=phase,
        duration=duration,
    )


def audit(folder, case, decisions):
    """Seed the time calculation from T alone. No 2T frequency data enter the fit."""
    solver = ContactHarmonics(*chain(4))
    pts = list(scan(solver, case, (10, 65), 1600))
    center = 45.656545
    chart = flip(case, intersections(solver, case, pts, center)[2], center)
    order = max(wide_orders(ORDERS[-1]))
    time_rows, audit_rows = [], []
    print("Flip", chart.k, flush=True)

    @cache
    def sections(tol):
        return tuple(chart.section(a, tol=tol) for a in (1e-4, 4e-3))

    for k in dict.fromkeys(r["k"] for r, _, _ in decisions):
        refs = []
        for tol, scale in [(1e-10, 0.5), (1e-12, 0.25)]:
            item = dict(k=k, flip=chart.k, tol=tol, step_scale=scale, error="")
            try:
                z = chart.fixed(k, *sections(tol), tol=tol)
                item.update(amplitude=np.sqrt(z[-1]))
                ref = chart.reference(k, z, order, step_scale=scale)
                item.update(
                    step=ref.fit_step,
                    closure=ref.closure,
                    radius=ref.radius,
                    flow_radius=ref.flow_radius,
                    fd_radius=ref.fd_radius,
                    odd=np.linalg.norm(ref.displacement[1::2]),
                )
                refs.append(ref)
            except FAILURES as exc:
                item["error"] = str(exc)
            time_rows.append(item)
            _save(folder / "time.csv", time_rows)
        for row, step, out in decisions:
            if row["k"] != k:
                continue
            check = dict(**row, verified=False, stability="unresolved", audit_error="")
            if row["accepted"]:
                try:
                    check.update(compare(step, out, refs))
                except FAILURES as exc:
                    check.update(audit_error=str(exc))
            audit_rows.append(check)
        _save(folder / "audit.csv", audit_rows)
        print(
            "Verified",
            k,
            [r["method"] for r in audit_rows if r["k"] == k and r["verified"]],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", type=float)
    parser.add_argument(
        "--retry-seed",
        action="store_true",
        help="Use amplitude sections after a failed first order in the section, odd and wide paths",
    )
    parser.add_argument(
        "--section-krylov-order",
        type=int,
        help="Use a factored amplitude tangent and a low-order port preconditioner",
    )
    args = parser.parse_args()
    groups = {"primary": TARGETS, "extra": EXTRA} if args.targets is None else {"run": args.targets}
    if args.targets and (
        len(set(args.targets)) != len(args.targets) or not all(0 < k < np.inf for k in args.targets)
    ):
        parser.error("Need distinct finite positive stiffnesses")
    case = replace(CASES[31], omega=1.44, preload=0.13, step=0.001)
    policy = AdaptiveContact(
        (159, *range(351, 1184, 32)), probe=47, margin_factor=1, duration_rtol=0.01
    )
    settings = dict(
        groups=groups,
        orders=ORDERS,
        ramp=RAMP,
        section_krylov_order=args.section_krylov_order,
        retry_seed=args.retry_seed,
    )
    with record("adaptive", settings) as folder:
        seed = experiment(
            folder, case, (10, 65), [48], limit=1600, double=RAMP, double_policy=policy
        )
        decisions = frequency_paths(
            folder,
            case,
            seed,
            groups,
            section_krylov_order=args.section_krylov_order,
            retry_seed=args.retry_seed,
        )
        audit(folder, case, decisions)


if __name__ == "__main__":
    main()
