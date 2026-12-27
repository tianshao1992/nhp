"""装配公差对轴向响应的影响 / Sensitivity to the free fit, including installed gaps."""

import argparse

import numpy as np

from papers.output import table
from papers.shroud import Case, field_adjoint, recover, sectors

from .installation import PAPER, assemble, history, peaks, pressure, response, static_check


def check_stick(case):
    """Convergence of an adjoint and a finite difference cannot rule out missed slip."""
    if not np.max(case.orbit.false_stick(case.law)) <= 1e-9:
        raise ArithmeticError("Unresolved stick history, refine the friction integration")


def fit_gradient(frames, joint, solver="scipy"):
    """Solve the incremental problem at its FE anchor, then pull the adjoint back to δ."""
    model = joint.incremental
    hz = model.ref
    balance = model.balance(hz)
    orbit, lin = balance.newton(with_tangent=True)
    case = Case(model.surf, model.law, orbit, model.grid)
    check_stick(case)
    [(case, check)] = recover(frames, hz, [case], solver)
    slopes, dual = field_adjoint(
        frames, hz, case, lin, peaks.gradient(case), solver, by_point=True, offset=True
    )
    # P_i = N_i / w_i. The normal DC offset is −gap_i.
    force = slopes["preload"] / model.surf.area
    gap = -slopes["offset"][:, 0]
    full = joint.static.pullback(force, gap)
    frozen = joint.static.derivative(force)
    return case, full, frozen, dict(**check, dual=dual[-1])


def open_direction(joint, gradient):
    """Maximize the slope at unit area-weighted RMS, moving only unloaded patches."""
    area = joint.incremental.surf.area
    d = np.where(joint.static.gap > 0, gradient / area, 0.0)
    norm = np.sqrt(area @ d**2)
    if not norm > 0:
        raise ArithmeticError("No resolved free-gap direction")
    return d / norm


def compare(frames, model, overlap, directions, steps, solver="scipy"):
    """Independently reassemble and solve in total coordinates for each perturbation."""
    joint = assemble(model, overlap)
    static_check(frames[0], joint, solver)
    case, full, frozen, check = fit_gradient(frames, joint, solver)
    base = case.orbit
    arcs = base.contact_arcs(case.law)
    seed = base.displacement.copy()
    seed[0, :, 0] += joint.shift()[0]
    if directions is None:
        directions = {"open": open_direction(joint, full)}
    for name, direction in directions.items():
        direction = np.asarray(direction)
        limit = joint.static.step_limit(direction)
        for step in steps:
            if not 0 < step < np.inf:
                raise ValueError("Need a positive finite perturbation in µm")
            if step >= limit:
                raise ArithmeticError("Perturbation reaches a change of static contact set")
            trials = []
            load_change = 0.0
            for sign in (-1, 1):
                test = assemble(model, overlap + sign * step * direction)
                if not np.array_equal(test.static.load > 0, joint.static.load > 0):
                    raise ArithmeticError("Changed static contact set")
                load_change = max(load_change, np.max(abs(test.static.load - joint.static.load)))
                static_check(frames[0], test, solver)
                trial = response(test.total, model.ref, seed)
                check_stick(trial)
                orbit = trial.orbit
                if (
                    not np.array_equal(orbit.slipped, base.slipped)
                    or not np.array_equal(orbit.contact_arcs(trial.law), arcs)
                    or np.max(abs(orbit.displacement - seed)) > 0.01
                ):
                    raise ArithmeticError(
                        "Recheck branch or dynamic contact set with a smaller step"
                    )
                trials.append(trial)
            if not np.any(direction[joint.static.load > 0]) and load_change > 1e-10:
                raise ArithmeticError("Changing only open gaps altered the installed load")
            checks = [row for _, row in recover(frames, model.ref, trials, solver)]
            minus, plus = (abs(c.axial) for c in trials)
            yield dict(
                hz=model.ref,
                axial_um=abs(case.axial),
                static_open=np.count_nonzero(joint.static.gap),
                dynamic_slip=np.count_nonzero(base.slipped),
                direction=name,
                step_um=step,
                static_limit_um=limit,
                max_load_change_N=load_change,
                pressure_only=frozen @ direction,
                full=full @ direction,
                central=(plus - minus) / (2 * step),
                dual=check["dual"],
                max_field_N=max(row["field_bound_N"] for row in [check, *checks]),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(1, 2, 3, 5), default=1)
    parser.add_argument("--harmonics", type=int, default=7)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--steps", type=float, nargs="+", default=[0.001, 0.0005])
    parser.add_argument("--means", type=float, nargs="+")
    parser.add_argument(
        "--unloaded", action="store_true", help="Maximize the slope on open patches only"
    )
    args = parser.parse_args()
    s, h = args.split, args.harmonics
    frames, model, *_ = peaks.prepare(s, h, 512, args.solver)
    model = history.continuous(model)
    _, area, face = sectors(s)
    radial = pressure.radial(face, area)
    directions = None if args.unloaded else dict(uniform=np.ones_like(area), tilt=radial - 0.85)
    name = "open_fit" if args.unloaded else "fit_sensitivity"
    rows = []
    for mean in args.means or ([-0.4] if args.unloaded else [-5, -2, -0.4, 0.45]):
        delta = mean + 0.9 * radial
        for row in compare(frames, model, delta, directions, args.steps, args.solver):
            print(
                mean,
                row["direction"],
                row["pressure_only"],
                row["full"],
                row["central"],
                flush=True,
            )
            rows.append(dict(mean_um=mean, **row))
            table(PAPER, f"{name}_s{s}_h{h}", rows)


if __name__ == "__main__":
    main()
