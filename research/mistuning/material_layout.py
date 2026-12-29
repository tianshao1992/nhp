"""Rotor 67 换位 / Nominal stiffness vs re-equilibrated blade Young's moduli."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from nhp.fem.mistuning import WaveBasis, blade_peak, sweep
from research.full_annulus import td45
from research.mistuning import (
    arrangement,
    full,
    material_peak,
    material_projection,
    material_tangent,
    material_timing,
    peak_gradient,
    rotor_material,
    rotor_transfer,
    static_interface,
)
from research.mistuning.reduction import reduce
from research.mistuning.rotating import EO, LOSS

# One-based as on the plots. Include the gradient and nominal search controls.
CONTROLS = ((8, 10), (12, 19))


def truncate(basis, matrix, rank):
    """Same wave ordering as WaveBasis.system(modes=rank)."""
    n, k = basis.lam.shape
    if not 1 <= rank <= k:
        raise ValueError("Invalid wave order")
    mask = np.arange(n * k).reshape(n, k)[:, :rank].ravel()
    block = np.ix_(mask, mask)
    part = WaveBasis(
        basis.lam[:, :rank], basis.blade[block], basis.drive[:, :rank], basis.tip[:, :rank]
    )
    return part, matrix[block]


def peak(basis, matrix, delta):
    """Bracket a peak, then check all grid-visible local maxima by modal residues."""
    hz = np.linspace(*arrangement.BAND, 2501)
    keep = np.arange(0, basis.lam.size, basis.lam.shape[1])
    system = basis.system(delta, EO)
    y = arrangement.condensed(system, matrix, keep, hz).response
    i, j = np.unravel_index(abs(y).argmax(), y.shape)
    if not 0 < i < len(hz) - 1:
        raise ArithmeticError("Band does not bracket the control peak")
    p = blade_peak(basis, delta, EO, LOSS, j, (hz[i - 1], hz[i + 1]), feedback=matrix)
    (maximum, blade, frequency), _ = peak_gradient.pole_check(system, matrix, with_frequency=True)
    if (
        blade != j
        or not np.isclose(p.amplitude, maximum, rtol=1e-7, atol=0)
        or not np.isclose(p.hz, frequency, rtol=0, atol=1e-6)
    ):
        raise ArithmeticError("Check response envelope, controlling blade and peak frequency")
    print("Peak [Hz, µm, blade]", p.hz, 1e6 * p.amplitude, j + 1, flush=True)
    return p, j


def screen(basis, effective, gas, delta, *, check=False):
    """Recompute every distinct two-position interchange in each first-order model."""
    choices = dict.fromkeys(CONTROLS)
    table = {}
    for rank in (12, 18):
        for label, source in (("nominal", basis), ("material", effective)):
            start = clock()
            part, matrix = truncate(source, gas, rank)
            print(label, "modes per wave", rank, flush=True)
            ref, blade = peak(part, matrix, delta)
            pairs, _, amplitude, control = peak_gradient.swaps(
                part, matrix, delta, ref, blade, check=check
            )
            choices[tuple((pairs[amplitude.argmin()] + 1).tolist())] = None
            table[label, rank] = pairs + 1, amplitude, control
            print("Distinct swaps, seconds", len(pairs), clock() - start, flush=True)
    for label, (pairs, amplitude, control) in table.items():
        order = np.argsort(amplitude).argsort() + 1
        for pair in choices:
            (i,) = np.flatnonzero(np.all(pairs == pair, axis=1))
            print(
                label, "swap, rank, µm, blade", pair, order[i], 1e6 * amplitude[i], control[i] + 1
            )
    return tuple(choices)


def physical(sector, basis, free, feedback, delta, solve, hz, *, tol=1e-6, extended=False):
    """Recompute the projected solution and iterate the full FE residual."""

    def inverse(rhs):
        return solve(rhs.real) + 1j * solve(rhs.imag)

    matrix = feedback.project(sector, free)
    ref = sweep(*basis.system(delta, EO), [hz], LOSS, feedback=matrix, direct=True)[0]
    check = full.balance(
        sector,
        basis,
        free,
        inverse,
        delta,
        EO,
        hz,
        LOSS,
        modes=free.shape[-1],
        feedback=feedback,
        limit=24,
        tol=tol,
        extended=extended,
    )
    if not check.converged:
        raise ArithmeticError(f"Unresolved full response at {hz} Hz: {check.residuals}")
    err = np.linalg.norm(check.tips - ref) / np.linalg.norm(check.tips)
    print(
        "Physical [Hz, µm, blade], steps, residual, relative complex difference",
        hz,
        1e6 * abs(check.tips).max(),
        abs(check.tips).argmax() + 1,
        len(check.residuals) - 1,
        check.residuals[-1],
        err,
        flush=True,
    )
    return dict(
        physical_um=float(1e6 * abs(check.tips).max()),
        physical_blade=int(abs(check.tips).argmax() + 1),
        iterations=len(check.residuals) - 1,
        residual=check.residuals[-1],
        complex_error=float(err),
    )


def balanced_swaps(
    path,
    solver,
    *,
    first=0,
    stride=1,
    rank=12,
    refine=(),
    points=501,
    tol=1e-6,
    check_all=False,
    extended=False,
    all_peaks=False,
    recycle=False,
):
    """Re-equilibrate every exchange. Verify at its enriched peak frequency in full FE."""
    sector, d, u0, groups, _ = rotor_material.inputs(path, solver)
    pairs, patterns = peak_gradient.exchanges(d)
    if not 0 <= first <= len(pairs) or stride < 1 or not 3 <= rank <= 18:
        raise ValueError("Invalid starting layout, stride or wave rank")
    indices = range(first, len(pairs) + 1, stride)
    if refine:
        if first or stride != 1 or any(i not in indices for i in refine):
            raise ValueError("Choose explicit layout indices or a partition, not both")
        indices = dict.fromkeys(refine)
    part, feedback = rotor_transfer.with_feedback(sector, path, solver=solver)
    _, free = reduce(part, len(d), solver=solver, steps=4)
    with static_interface.inverse(part, len(d), solver) as solve:
        kernel, _ = rotor_material.impulse_response(part, groups, u0, len(d), inverse=solve)
        changes = material_projection.impulse_changes(groups, u0, part.expand(kernel), len(d))
        space = free[:, :, :rank]
        direction = material_projection.directions(part, space, changes, EO, solve)
        basis, waves = material_projection.enrich(part, space, direction)
        gas = feedback.project(part, waves)
        zero = np.zeros_like(d)
        base = np.repeat(u0.reshape(-1, 1), len(d), axis=1)
        # 每个候选从同一调谐构形开始，不使用前一排列的状态。
        for i in indices:
            start = clock()
            pattern = d if not i else patterns[i - 1]
            label = [] if not i else (pairs[i - 1] + 1).tolist()
            print("Layout", i, label, flush=True)
            u = rotor_material.equilibrate(part, groups, pattern, base, solve)
            spin = rotor_material.spin_load(part.m)

            def norm(v):
                return np.linalg.norm(rotor_material.residual(part, groups, spin, v, pattern))

            error = norm(u) / norm(base)
            if not error <= 1e-7:
                raise ArithmeticError(f"Unresolved static equilibrium for layout {i}")
            stored = tuple(material_projection.stiffness_changes(part, groups, pattern, u))
            dk = material_projection.project_changes(part, waves, stored)
            p, j = peak(basis, gas + (1 + 1j * LOSS) * dk, zero)
            added = material_projection.AddedStiffness(stored, dk, feedback)
            checked = physical(
                part, basis, waves, added, zero, solve, p.hz, tol=tol, extended=extended
            )
            if refine:
                verified = material_peak.sweep(
                    part,
                    basis,
                    waves,
                    solve,
                    added,
                    points=points,
                    tol=tol,
                    check_all=check_all,
                    extended=extended,
                    all_peaks=all_peaks,
                    recycle=recycle,
                )
                if verified["peaks"][0]["peak_um"] < checked["physical_um"] * (1 - 1e-7):
                    raise ArithmeticError(
                        "Physical peak is below an observed single-frequency value"
                    )
                checked["refined"] = verified
            del stored, added
            yield dict(
                index=i,
                pair=label,
                modes=rank,
                static_error=float(error),
                hz=float(p.hz),
                amplitude_um=float(p.amplitude * 1e6),
                blade=int(j + 1),
                seconds=clock() - start,
                **checked,
            )


def verify_layouts(
    part, groups, base, impulse, basis, effective, free, feedback, delta, pairs, solver
):
    """Rebalance selected permutations with fixed EO2 pressure and fixed gas feedback."""
    base = base.reshape(-1, 1)
    zero = np.zeros_like(delta)
    gas = feedback.project(part, free)
    with static_interface.inverse(part, len(delta), solver, cache=True) as solve:
        start = clock()
        kernel, history = rotor_material.impulse_response(
            part, groups, base.reshape(groups.x.shape), len(delta), inverse=solve
        )
        diff = np.linalg.norm(part.expand(kernel) - impulse) / np.linalg.norm(impulse)
        print(
            "Reused ring derivative seconds, residual, relative change",
            clock() - start,
            max(row[-1] for row in history),
            diff,
            flush=True,
        )
        if not diff < 1e-6:
            raise ArithmeticError("Independent-wave and interface sensitivities disagree")
        for pair in (None, *pairs):
            print("Checking", pair, flush=True)
            d = delta.copy()
            if pair is not None:
                i, j = np.array(pair) - 1
                d[[i, j]] = d[[j, i]]
            if pair is None:
                p, _ = peak(basis, gas, d)
                physical(part, basis, free, feedback, d, solve, p.hz)
                du = material_tangent.apply_pattern(impulse, d)
                h = 0.01
                changes = tuple(
                    material_projection.stiffness_difference(
                        groups, h * d, base - h * du, base + h * du, h
                    )
                )
                dk = material_projection.project_changes(part, free, changes)
                dk_impulse = effective.system(d, EO)[0] - basis.system(zero, EO)[0]
                print(
                    "Linear change vs single impulse",
                    np.linalg.norm(dk - dk_impulse) / np.linalg.norm(dk),
                    flush=True,
                )
                p, _ = peak(basis, gas + (1 + 1j * LOSS) * dk, zero)
                physical(
                    part,
                    basis,
                    free,
                    material_projection.AddedStiffness(changes, dk, feedback),
                    zero,
                    solve,
                    p.hz,
                )
                del changes
            # Start afresh at the tuned state. The first derivative is only used for screening.
            u = rotor_material.equilibrate(part, groups, d, np.repeat(base, len(d), axis=1), solve)
            changes = tuple(material_projection.stiffness_changes(part, groups, d, u))
            if pair is None:
                material_timing.projection(part, free, changes[0])
            dk = material_projection.project_changes(part, free, changes)
            for rank in (12, 18):
                block, a = truncate(basis, gas + (1 + 1j * LOSS) * dk, rank)
                p, _ = peak(block, a, zero)
            physical(
                part,
                basis,
                free,
                material_projection.AddedStiffness(changes, dk, feedback),
                zero,
                solve,
                p.hz,
            )
            del changes


def study(path=td45.DEFAULT, solver="scipy", *, check=False, verify=False):
    sector, d, u0, groups, _ = rotor_material.inputs(path, solver)
    part, feedback = rotor_transfer.with_feedback(sector, path, solver=solver)
    basis, free = reduce(part, len(d), solver=solver, steps=4)
    kernel, _ = rotor_material.impulse_response(part, groups, u0, len(d), solver)
    impulse = part.expand(kernel)
    energy = material_projection.impulse_energy(part, free, groups, u0, impulse)
    effective = replace(basis, blade=energy)
    pairs = screen(basis, effective, feedback.project(part, free), d, check=check)
    if verify:
        verify_layouts(
            part, groups, u0, impulse, basis, effective, free, feedback, d, pairs, solver
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=td45.DEFAULT)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--check", action="store_true", help="Recheck all swaps by modal residues")
    parser.add_argument(
        "--verify", action="store_true", help="Rebalance selected layouts and check full FE"
    )
    parser.add_argument(
        "--balanced-swaps", type=Path, help="New JSONL file for expensive re-equilibrated swaps"
    )
    parser.add_argument("--first", type=int, default=0, help="Zero means original layout")
    parser.add_argument("--stride", type=int, default=1, help="Partition independent jobs")
    parser.add_argument(
        "--refine", type=int, nargs="+", help="Full frequency checks by layout index"
    )
    parser.add_argument("--points", type=int, default=501)
    parser.add_argument("--tangent-tol", type=float, default=1e-6)
    parser.add_argument(
        "--extended", action="store_true", help="Wider final residuals for tangent solves"
    )
    parser.add_argument("--check-all", action="store_true", help="Reassemble every grid residual")
    parser.add_argument(
        "--all-peaks", action="store_true", help="Refine all visible interior blade peaks"
    )
    parser.add_argument(
        "--recycle",
        action="store_true",
        help="Initialize the tangent from physical frequency snapshots",
    )
    args = parser.parse_args()
    if args.refine and not args.balanced_swaps:
        parser.error("--refine requires --balanced-swaps")
    if not args.refine and (
        args.all_peaks
        or args.recycle
        or args.extended
        or args.check_all
        or args.points != 501
        or args.tangent_tol != 1e-6
    ):
        parser.error("Physical sweep controls require --refine")
    if args.points < 3 or not 0 < args.tangent_tol <= 1e-6:
        parser.error("Need at least 3 points and tangent tolerance in (0, 1e-6]")
    if args.balanced_swaps:
        if args.check or args.verify:
            parser.error("Balanced swaps already include peak and physical checks")
        with args.balanced_swaps.open("x", encoding="utf8") as file:
            for row in balanced_swaps(
                args.file,
                args.solver,
                first=args.first,
                stride=args.stride,
                refine=args.refine,
                points=args.points,
                tol=args.tangent_tol,
                check_all=args.check_all,
                extended=args.extended,
                all_peaks=args.all_peaks,
                recycle=args.recycle,
            ):
                print(json.dumps(row, allow_nan=False), file=file, flush=True)
    else:
        if args.first or args.stride != 1:
            parser.error("--first and --stride require --balanced-swaps")
        study(args.file, args.solver, check=args.check, verify=args.verify)
