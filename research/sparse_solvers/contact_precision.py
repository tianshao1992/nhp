"""High normal penalty. Separate mixed equilibrium, field recovery and harmonic work."""

import argparse
from math import sqrt
from time import perf_counter

import numpy as np

from nhp import HBConfig
from nhp.analysis import contact_cycle
from nhp.fem import ContactHarmonics, FEMatrices
from nhp.forces import Friction
from nhp.local import SolverError
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_order import _work
from research.sparse_solvers.run import record


def opening(k, common):
    """Manufactured H1 orbit. N = max(cos θ, 0) and dₜ = cos θ.

    From −π/2 to π/2 the shear follows cos θ, 3 cos θ − 2, then −cos θ
    with switches at 0 and π/3. 外加同向运动只改变绝对坐标。
    """
    pi = np.pi
    d = np.array([[0.0, 0.0], [1.0, 1 / k]])
    force = np.array(
        [
            [np.sqrt(3) / pi - 1 / 3, 1 / pi],
            [2 / 3 - np.sqrt(3) / (2 * pi) + 0.5j / pi, 0.5],
        ]
    )
    # Z₀ = 2I, Z₁ = I, VᵀV = 2I.
    b = np.column_stack([force + d / 2, [0.0, common]])
    return b, d, force


def _measure(solver, fe, v, loads, w, b, law, cfg, initial, polish, port_atol):
    before = solver.factorizations
    start = perf_counter()
    row = dict(passed=False, field_passed=None, error=None)
    try:
        out = solver.solve(
            w,
            b,
            law,
            cfg,
            initial=initial,
            reuse_state=True,
            polish=polish,
            port_atol=port_atol,
        )
    except (ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
        out = None
        row["error"] = str(exc)
    row.update(ms=1e3 * (perf_counter() - start), factorizations=solver.factorizations - before)
    if out is not None:
        cycle = contact_cycle(law, out.displacement)
        field = contact_cycle(law, (v.T @ out.x.T).T)
        work = _work(fe, loads, w, b[1], out, cycle)
        row.update(
            residual=out.residual,
            port_error=out.port_error,
            mismatch=out.mismatch,
            field_residual=out.field_residual,
            field_passed=bool(out.field_residual <= 1e-8),
            reaction_gap=out.reaction_gap,
            open_fraction=cycle.open_fraction,
            sliding_fraction=cycle.sliding_fraction,
            normal_peak=cycle.normal_peak,
            loss=cycle.loss,
            field_loss=field.loss,
            field_open=field.open_fraction,
            **work,
            passed=bool(work["work_defect"] <= 1e-8 and work["harmonic_defect"] <= 1e-8),
        )
    return row, out


def manufactured(stiffness, common, backend="analytic", port_atol=2e-10):
    """Each load starts from its free linear response. No exact seed."""
    fe = FEMatrices(K=2 * np.eye(4), M=np.eye(4))
    v = np.vstack([np.eye(2), -np.eye(2)])
    loads = np.column_stack([v, [0, 1, 0, 1]])
    solver = ContactHarmonics(fe, v, loads)
    cfg = HBConfig(1, 128, backend)
    for k in stiffness:
        law = Friction((0, 1), 3, k, 0, 1, integration="event")
        for shift in common:
            b, d, force = opening(k, shift)
            row, out = _measure(solver, fe, v, loads, 1, b, law, cfg, None, False, port_atol)
            if out is not None:
                errors = (
                    np.max(abs((out.displacement - d) * [1, k])),
                    np.max(abs(out.reaction - force)),
                    abs(row["loss"] - 0.5),
                    abs(row["open_fraction"] - 0.5),
                    abs(row["sliding_fraction"] - 1 / 3),
                )
                row.update(
                    exact_error=np.max(errors),
                    passed=bool(row["passed"] and np.max(errors) <= 1e-8),
                )
            yield dict(k=k, common=shift, **row)


def _ramp(stiffness, attempt, substeps):
    """Retry a failed positive parameter step in log space. Keep every attempt."""
    previous = seed = None
    for target in stiffness:
        pending = [target]
        for trial in range(substeps + 1):
            k = pending[-1]
            row, out = attempt(k, seed, True)
            yield dict(k=k, target=target, trial_index=trial, seed_k=previous, path="ramp", **row)
            if row["passed"]:
                previous, seed = k, out.displacement
                pending.pop()
                if not pending:
                    break
            elif previous is None:
                break
            else:
                middle = sqrt(previous) * sqrt(k)
                if not min(previous, k) < middle < max(previous, k):
                    break
                pending.append(middle)


def study(
    stiffness,
    frequencies,
    preloads,
    *,
    nodes=4,
    harmonics=3,
    backend="analytic",
    port_atol=2e-10,
    compare_starts=False,
    substeps=0,
):
    """Compare LM and polishing from the same last accepted stiffness on a two-axis chain."""
    fe, v, loads = chain(nodes)
    solver = ContactHarmonics(fe, v, loads)
    cfg = HBConfig(harmonics, max(128, 4 * harmonics), backend)
    b = np.zeros((harmonics + 1, 2), complex)
    b[1] = [1.0, -1j]
    for w in frequencies:
        for preload in preloads:

            def attempt(k, initial, polish):
                law = Friction((0, 1), 2, k, preload, 0.3, integration="event")
                return _measure(solver, fe, v, loads, w, b, law, cfg, initial, polish, port_atol)

            if substeps:
                for row in _ramp(stiffness, attempt, substeps):
                    yield dict(omega=w, preload=preload, **row)
                continue
            seed = previous = None
            for k in stiffness:
                paths = [("lm", seed, False), ("polish", seed, True)]
                if compare_starts and seed is not None:
                    paths.append(("free", None, True))
                accepted = None
                for name, initial, polish in paths:
                    row, out = attempt(k, initial, polish)
                    if name == "polish" and row["passed"]:
                        accepted = out.displacement
                    if name == "free" and row["passed"] and accepted is not None:
                        row["start_difference"] = np.max(abs(out.displacement - accepted))
                    yield dict(
                        omega=w,
                        preload=preload,
                        k=k,
                        path=name,
                        seed_k=None if initial is None else previous,
                        **row,
                    )
                    del out
                if accepted is not None:
                    seed, previous = accepted, k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stiffness", nargs="+", type=float, default=[10.0**j for j in range(1, 14)]
    )
    parser.add_argument("--common", nargs="+", type=float, help="Run the H1 manufactured orbit")
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--harmonics", type=int, default=3)
    parser.add_argument("--frequencies", nargs="+", type=float, default=[1.4])
    parser.add_argument("--preloads", nargs="+", type=float, default=[0, 0.15, 0.5, 5])
    parser.add_argument("--compare-starts", action="store_true")
    parser.add_argument(
        "--substeps", type=int, default=0, help="Extra log-step attempts per target"
    )
    parser.add_argument("--backend", choices=["ad", "analytic"], default="analytic")
    parser.add_argument("--port-atol", type=float, default=2e-10)
    args = parser.parse_args()
    if not all(0 < k < np.inf for k in args.stiffness):
        parser.error("Choose positive finite stiffnesses")
    if args.substeps < 0 or (args.substeps and (args.compare_starts or args.common is not None)):
        parser.error("Use nonnegative --substeps on the chain only, without --compare-starts")
    if args.common is not None:
        settings = {k: vars(args)[k] for k in ("stiffness", "common", "backend", "port_atol")}
        series = manufactured(**settings)
    else:
        settings = {k: v for k, v in vars(args).items() if k != "common"}
        series = study(**settings)
    with record("contact-precision", settings) as folder:
        rows = []
        for row in series:
            rows.append(row)
            print(row["k"], row.get("path", "exact"), row["error"] or row["passed"], flush=True)
            if row.get("target", row["k"]) == args.stiffness[-1]:
                fields = dict.fromkeys(k for r in rows for k in r)
                write_csv(folder / "precision.csv", [fields | r for r in rows])


if __name__ == "__main__":
    main()
