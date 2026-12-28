"""转速、温升与气动反馈 / Forced Rotor 67 response about a tuned equilibrium."""

import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np

from nhp.fem.mistuning import sweep
from research.mistuning import aero, finite_spin, pressure, rotor67
from research.mistuning.full import balance, static_inverse
from research.mistuning.reduction import reduce

LOSS = 0.01
EO = -2  # +2 in the full-ring input using exp(+i EO θ)


def operating_point(
    *,
    solver="scipy",
    speed=aero.SPEED,
    rise=28.0,
    steps=2,
    method="shared",
    order=9,
    predictor=True,
):
    """Use the tangent at one tuned equilibrium, including centrifugal load stiffness."""
    x, cells, faces, groups, panels, samples, tip, delta = rotor67.inputs()
    force = pressure.mapped_force(x, cells, panels, samples, method=method, order=order)
    part = rotor67.assemble(x, cells, faces, groups, force, tip)
    if speed == 0 and rise == 0:
        return part, delta
    material = dict(young=220e9, poisson=0.3, thermal=1.2e-5 * rise)
    state = finite_spin.equilibrium(
        x,
        cells,
        part.m,
        part.t0 + part.t1,
        speed=speed,
        steps=steps,
        solver=solver,
        predictor=predictor,
        **material,
    )
    print("Static relative residuals", state.history)
    print(
        "Maximum static displacement [mm]", 1e3 * np.linalg.norm(state.displacement, axis=1).max()
    )
    # Only the blade material tangent scales. Do not scale the spin softening or disk.
    blade, _ = finite_spin.tangent(x, cells[:1140], state.displacement, **material)
    return replace(part, k=state.stiffness, blade=blade), delta


def prepare(solver, *, solid_tie=False, mapped=False, **options):
    """Keep legacy controls independent of the fixed TD45 centroid-load case."""
    if mapped:
        if solid_tie or options:
            raise ValueError("The mapped case specifies its complete operating point")
        from research.mistuning import rotor_transfer

        print("Prestress and load model", rotor_transfer.__name__)
        return rotor_transfer.operating_point(solver=solver)
    build = operating_point
    if solid_tie:
        from research.mistuning import rotor_steady

        build = rotor_steady.operating_point
    print("Prestress model", build.__module__)
    part, delta = build(solver=solver, **options)
    return part, delta, aero.study(solver=solver)


def compare(system, matrix, hz, repeats=3):
    """Direct complex solves vs right eigenvectors on the very same projected operator."""
    times = {False: [], True: []}
    for i in range(repeats + 1):
        y = {}
        for direct in (True, False) if i % 2 == 0 else (False, True):
            start = perf_counter()
            y[direct] = sweep(*system, hz, LOSS, direct=direct, feedback=matrix)
            elapsed = perf_counter() - start
            if i:
                times[direct].append(elapsed)
        error = np.linalg.norm(y[True] - y[False]) / np.linalg.norm(y[True])
        print("Relative complex difference", error)
        if not error < 1e-7:
            raise ArithmeticError("Pole expansion failed the independent solve check")
    for direct, values in times.items():
        print(
            "direct" if direct else "poles",
            "[min, median, max] s",
            np.percentile(values, [0, 50, 100]),
        )


def verify(part, delta, basis, free, feedback, solver, hz):
    """Both controls use the same structural preconditioner and coarse modes."""
    passed = True
    with static_inverse(part, len(delta), solver) as solve:
        for active in (None, feedback):
            matrix = active.project(part, free) if active else None
            y = sweep(*basis.system(delta, EO), hz, LOSS, feedback=matrix)
            for h, tip in zip(hz, y, strict=True):
                start = perf_counter()
                check = balance(
                    part, basis, free, solve, delta, EO, h, LOSS, modes=4, feedback=active
                )
                err = (
                    np.linalg.norm(tip - check.tips) / np.linalg.norm(check.tips)
                    if check.converged
                    else np.nan
                )
                print(
                    "full",
                    bool(active),
                    h,
                    check.converged,
                    len(check.residuals) - 1,
                    check.residuals[-1],
                    err,
                    perf_counter() - start,
                    flush=True,
                )
                passed &= check.converged and err < 1e-3
    if not passed:
        raise ArithmeticError("One or more physical checks exceeded the residual or tip tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--steps", type=int, default=2, help="Static load increments")
    parser.add_argument("--blocks", type=int, default=4, help="Inverse Krylov blocks per wave")
    parser.add_argument("--no-predictor", action="store_true")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--mapped", action="store_true", help="Use the TD45 centroid load model")
    model.add_argument(
        "--solid-tie",
        action="store_true",
        help="Use the complete TD45 solid tie, logarithmic stress and automatic integration model",
    )
    parser.add_argument("--cold", action="store_true", help="Keep rotation but omit thermal strain")
    parser.add_argument("--legacy-load", action="store_true", help="Global IDW4 at 3×3 face points")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument(
        "--reference", action="store_true", help="Read the four official plots online"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    options = {}
    if args.mapped:
        if args.legacy_load or args.steps != 2 or args.cold or args.no_predictor:
            parser.error("--mapped uses the fixed TD45 reference settings")
    else:
        options.update(
            steps=args.steps, rise=0.0 if args.cold else 28.0, predictor=not args.no_predictor
        )
        if args.legacy_load:
            options.update(method="IDW4", order=3)
    part, delta, feedback = prepare(
        args.solver, solid_tie=args.solid_tie, mapped=args.mapped, **options
    )
    print("Read, assembly, prestress and aero [s]", perf_counter() - start)
    start = perf_counter()
    basis, free = reduce(part, len(delta), solver=args.solver, steps=args.blocks)
    matrix = feedback.project(part, free)
    print("Reduction and projection [s]", perf_counter() - start)
    print("First fifteen tuned [Hz]", np.sqrt(np.sort(basis.lam.ravel())[:15]) / (2 * np.pi))
    hz = np.linspace(503.76, 553.76, 2501)
    print("EO, mistuned, aero, Hz, blade (1-based), peak [µm], maximum at 522.76 Hz [µm]")
    for eo in (EO, -EO):
        for pattern, a in ((0 * delta, None), (delta, None), (delta, matrix)):
            response = sweep(*basis.system(pattern, eo), hz, LOSS, feedback=a)
            amp = 1e6 * abs(response)
            j, k = np.unravel_index(amp.argmax(), amp.shape)
            print(
                eo,
                bool(pattern.any()),
                a is not None,
                hz[j],
                k + 1 if pattern.any() else "all",
                amp[j, k],
                amp[950].max(),
            )
            if eo == EO and a is not None:
                print("522.76 Hz per blade [µm]", amp[950])
                # Official untuned sweep begins at 504.76 Hz, with a 1 Hz step.
                coarse = amp[50::50]
                r, c = np.unravel_index(coarse.argmax(), coarse.shape)
                print("Official grid maximum [Hz, blade, µm]", hz[50::50][r], c + 1, coarse[r, c])
    if args.timing:
        compare(basis.system(delta, EO), matrix, hz[::10])
    if args.reference:
        from research.mistuning import rotor_reference as figures

        for case in (False, True):
            ref = figures.read(case)
            y = sweep(
                *basis.system(delta if case else 0 * delta, EO),
                ref.frequency,
                LOSS,
                feedback=matrix if case else None,
            )
            print("Official grid, mistuned", case, figures.compare(ref, ref.frequency, y))
    if args.verify:
        verify(
            part,
            delta,
            basis,
            free,
            feedback,
            args.solver,
            [504.76, 517.76, 518.42, 522.76, 524.12, 553.76],
        )


if __name__ == "__main__":
    main()
