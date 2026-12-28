"""Rotor 67 非周期热平衡 / Re-equilibrate the blade modulus pattern at operating speed."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from nhp.fem.mistuning import sweep
from research.full_annulus import td45
from research.mistuning import (
    full,
    material_projection,
    material_tangent,
    material_timing,
    rotor_material,
    rotor_reference,
    rotor_transfer,
    static_interface,
)
from research.mistuning.material_projection import (
    AddedStiffness,
    impulse_changes,
    impulse_energy,
    project_changes,
    stiffness_changes,
)
from research.mistuning.reduction import reduce
from research.mistuning.rotating import EO, LOSS
from research.mistuning.rotor_material import THERMAL, equilibrate, impulse_response, residual


@dataclass
class States:
    """Physical displacements [m] in sector-local coordinates."""

    base: np.ndarray
    impulse: np.ndarray
    first: np.ndarray
    balanced: np.ndarray
    one_blade: tuple | None


def rebalance(
    sector, groups, u0, delta, apply, *, tol=1e-7, limit=14, patterns=0, check_blade=False
):
    """One exact first derivative followed by frozen-tangent iteration on the true residual."""
    delta = np.asarray(delta)
    if (
        delta.ndim != 1
        or len(delta) < 2
        or delta.dtype.kind not in "iuf"
        or not np.isfinite(delta).all()
        or (delta <= -1).any()
        or not 0 < tol < 1
        or isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
    ):
        raise ValueError("Expected a valid relative change per blade and 0 < tol < 1")
    start = clock()
    base = u0.ravel()[:, None]
    fb = material_tangent.force(groups.blade, u0, THERMAL)
    rhs = -sector.assemble(fb[:, None] * delta)
    scale = np.linalg.norm(rhs)
    if not scale > 0:
        raise ValueError("Need a nonzero assembled perturbation")
    kernel, history = impulse_response(sector, groups, u0, len(delta), inverse=apply)
    first = sector.expand(material_tangent.apply_pattern(kernel, delta))
    jac = rotor_material.jacobian(groups, u0, sector.m)
    diff = sector.assemble(np.column_stack([jac(column) for column in first.T])) - rhs
    linear_error = np.linalg.norm(diff) / scale
    if not linear_error < 1e-7:
        raise ArithmeticError(f"Linearized static residual {linear_error}")
    print("Ring sensitivity and checks seconds", clock() - start)
    # 将统一扰动的响应逐片复制，作为忽略跨扇区影响的对照。
    # Keep trace compatibility by applying the copy to independent DOFs.
    uncoupled = sector.expand(kernel.sum(1, keepdims=True) * delta)
    print(
        "Uniform-copy relative displacement error, linear residual",
        np.linalg.norm(uncoupled - first) / np.linalg.norm(first),
        np.linalg.norm(sector.assemble(np.column_stack([jac(v) for v in uncoupled.T])) - rhs)
        / scale,
        flush=True,
    )
    direction = sector.expand(kernel)
    sensor = direction[sector.tip]
    if sensor @ sensor > 0:
        if patterns:
            material_timing.patterns(sensor, delta, patterns)
        print(
            "Fraction of squared tip sensitivity outside loaded blade",
            1 - sensor[0] ** 2 / (sensor @ sensor),
            flush=True,
        )
    print(
        "Worst wave initial/final residual, assembled residual",
        max(row[0] for row in history),
        max(row[-1] for row in history),
        linear_error,
        flush=True,
    )
    spin = rotor_material.spin_load(sector.m)
    for alpha in (0.25, 0.5, 1.0):
        r = residual(sector, groups, spin, base + alpha * first, alpha * delta)
        print(
            "Scale, first-order residual / full perturbation",
            alpha,
            np.linalg.norm(r) / scale,
            flush=True,
        )
    one_blade = None
    u = equilibrate(sector, groups, delta, base + first, apply, scale=scale, tol=tol, limit=limit)
    if check_blade:
        # Start at the tuned solution for both signs, independently of the derivative.
        pair = []
        for change in (-0.01, 0.01):
            print("Independent equilibrium for blade 1", change, flush=True)
            d = np.zeros_like(delta, dtype=float)
            d[0] = change
            trial = np.repeat(base, len(d), axis=1)
            pair.append(equilibrate(sector, groups, d, trial, apply, tol=tol, limit=limit))
        one_blade = tuple(pair)
        fd = (pair[1] - pair[0]) / 0.02
        print(
            "Independent blade-1 displacement derivative difference",
            np.linalg.norm(fd - direction) / np.linalg.norm(fd),
            flush=True,
        )
    print(
        "Relative first-order displacement error",
        np.linalg.norm(u - base - first) / np.linalg.norm(u - base),
    )
    print(
        "Tip UZ change [µm] min/max",
        1e6 * np.percentile((u - base)[sector.tip], [0, 100]),
        flush=True,
    )
    return States(base, direction, base + first, u, one_blade)


def verify_balance(part, basis, free, added, hz, tip, nominal, solve, *, enriched=None):
    """Physical ring residual at band ends, nominal and new peaks and the frame."""
    count, _, rank = free.shape
    peak = abs(tip).max(1).argmax()
    original = abs(nominal).max(1).argmax()
    frame = np.abs(hz - 522.76).argmin()
    indices = sorted({0, original, frame, peak, len(hz) - 1})
    # ΔK is already in added. Pass zero scalar changes to avoid double counting.
    material_timing.inverse(part, count, solve)

    def inverse(rhs):
        return solve(rhs.real) + 1j * solve(rhs.imag)

    for i in indices:
        start = clock()
        check = full.balance(
            part,
            basis,
            free,
            inverse,
            np.zeros(count),
            EO,
            hz[i],
            LOSS,
            modes=rank,
            feedback=added,
            limit=24,
        )
        err = np.linalg.norm(check.tips - tip[i]) / np.linalg.norm(check.tips)
        print(
            "Physical Hz, steps, residual, relative complex tip difference, seconds",
            hz[i],
            len(check.residuals) - 1,
            check.residuals[-1],
            err,
            clock() - start,
            flush=True,
        )
        if not check.converged:
            raise ArithmeticError(f"Unresolved physical response at {hz[i]} Hz")

        if enriched is not None:
            enriched_basis, new_free, feedback, y = enriched
            print(
                "Replaced directions, Hz and complex difference",
                hz[i],
                np.linalg.norm(check.tips - y[i]) / np.linalg.norm(check.tips),
                flush=True,
            )
            if i == peak:
                repeat = full.balance(
                    part,
                    enriched_basis,
                    new_free,
                    inverse,
                    np.zeros(count),
                    EO,
                    hz[i],
                    LOSS,
                    modes=rank,
                    feedback=feedback,
                    limit=24,
                )
                if not repeat.converged:
                    raise ArithmeticError("Material directions failed the physical check")
                print(
                    "Repeating physical peak, steps, residual, difference",
                    len(repeat.residuals) - 1,
                    repeat.residuals[-1],
                    np.linalg.norm(repeat.tips - check.tips) / np.linalg.norm(check.tips),
                    flush=True,
                )


def response(path, groups, sector, delta, states, solver, modes, *, solve=None, enrich=False):
    """Hold the pressure and feedback operator fixed to isolate the structural change."""
    part, feedback = rotor_transfer.with_feedback(sector, path, solver=solver)
    basis, free = reduce(part, len(delta), solver=solver, steps=4)
    if not 2 <= modes <= free.shape[-1]:
        raise ValueError("Invalid number of wave coordinates")
    free = free[:, :, :modes]
    k0, f, tip = basis.system(0 * delta, EO, modes=modes)
    nominal = basis.system(delta, EO, modes=modes)[0]
    shapes = [part.trace(j, len(delta)) @ v for j, v in enumerate(free)]
    material = type(basis).project(basis.lam[:, :modes], shapes, sector.blade, part.force, part.tip)
    del shapes
    fixed = material.system(delta, EO)[0]
    gas = feedback.project(part, free)
    hz = rotor_reference.frequency(True)
    frame = np.abs(hz - 522.76).argmin()

    start = clock()
    effective = impulse_energy(part, free, groups, states.base, states.impulse)
    wave = replace(material, blade=effective)
    print("Unit-blade derivative seconds", clock() - start, flush=True)
    k = 2 * modes
    freq = np.sqrt(wave.lam[2, 0]) / (2 * np.pi)
    print(
        "Uniform EO2 slope from impulse, Hz per 1%",
        0.01 * effective[k, k].real / (8 * np.pi**2 * freq),
        flush=True,
    )
    if states.one_blade is not None:
        reference = impulse_energy(
            part, free, groups, states.base, states.impulse, pair=states.one_blade
        )
        for step in (1, modes):
            diff = effective[::step, ::step] - reference[::step, ::step]
            print(
                "Impulse energy stride, relative difference vs equilibrated ±1%",
                step,
                np.linalg.norm(diff) / np.linalg.norm(reference[::step, ::step]),
                flush=True,
            )
    models = {"nominal": nominal, "fixed": fixed, "effective": wave.system(delta, EO)[0]}
    stored = None
    for tag, u in (("linear displacement", states.first), ("balanced", states.balanced)):
        start = clock()
        local = stiffness_changes(sector, groups, delta, u)
        if solve is not None and tag == "balanced":
            # Keep 22 separate sparse changes only for repeated physical actions.
            stored = tuple(local)
            local = stored
        models[tag] = k0 + project_changes(part, free, local)
        print(tag, "projection seconds", clock() - start, flush=True)
    previous = None
    for rank in sorted({modes // 2, modes}):
        keep = np.arange(len(k0)).reshape(len(delta), modes)[:, :rank].ravel()
        block = np.ix_(keep, keep)
        output = {}
        for tag, k in models.items():
            matrix = k[block]
            eig = np.linalg.eigvalsh(matrix)
            if eig[0] <= 0:
                raise ArithmeticError("Nonpositive reduced stiffness")
            frequencies = np.sqrt(eig) / (2 * np.pi)
            system = (matrix, f[keep], tip[:, keep])
            y = sweep(*system, hz, LOSS, feedback=gas[block])
            if tag == "balanced":
                direct = sweep(*system, hz, LOSS, feedback=gas[block], direct=True)
                print(
                    "Complex difference vs direct",
                    np.linalg.norm(y - direct) / np.linalg.norm(direct),
                )
            output[tag] = y
            i, j = np.unravel_index(abs(y).argmax(), y.shape)
            print(
                tag,
                "rank, first family [Hz], peak [Hz, µm, blade], 522.76 Hz [µm, blade]",
                rank,
                frequencies[[0, len(delta) - 1]],
                hz[i],
                1e6 * abs(y[i, j]),
                j + 1,
                1e6 * abs(y[frame]).max(),
                abs(y[frame]).argmax() + 1,
                flush=True,
            )
        truth = output["balanced"]
        if previous is not None:
            print(
                "Balanced response change upon basis enrichment",
                np.linalg.norm(truth - previous) / np.linalg.norm(truth),
                flush=True,
            )
        previous = truth
        for tag, y in output.items():
            diff = np.linalg.norm(y - truth) / np.linalg.norm(truth)
            env = np.linalg.norm(abs(y).max(1) - abs(truth).max(1)) / np.linalg.norm(
                abs(truth).max(1)
            )
            print(tag, "relative complex and envelope changes", diff, env)
    if stored is not None:
        material_timing.projection(part, free, stored[0])
        added = AddedStiffness(stored, models["balanced"] - k0, feedback)
        print(
            "Stored differences [MiB]",
            sum(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes for mat in stored) / 2**20,
            flush=True,
        )
        enriched = None
        if enrich:
            start = clock()
            shifts = impulse_changes(groups, states.base, states.impulse, len(delta))
            directions = material_projection.directions(part, free, shifts, EO, solve)
            updated, new_free = material_projection.enrich(part, free, directions)
            print("Material basis update seconds", clock() - start, flush=True)
            correction = AddedStiffness(stored, project_changes(part, new_free, stored), feedback)
            matrix = correction.project(part, new_free)
            y = sweep(*updated.system(0 * delta, EO), hz, LOSS, feedback=matrix, direct=True)
            print(
                "New basis grid peak Hz / µm",
                hz[abs(y).max(1).argmax()],
                1e6 * abs(y).max(),
                flush=True,
            )
            enriched = updated, new_free, correction, y
        verify_balance(
            part, basis, free, added, hz, truth, output["nominal"], solve, enriched=enriched
        )


def study(path, solver, *, modes=0, patterns=0, verify=False, enrich=False):
    if enrich and (not verify or modes < 3):
        raise ValueError("Material directions require --verify and at least three modes")
    if (modes and not 2 <= modes <= 18) or (verify and not modes) or patterns < 0:
        raise ValueError("Use 2–18 modes for verification and a nonnegative pattern count")
    sector, d, u0, groups, _ = rotor_material.inputs(path, solver)
    start = clock()
    with static_interface.inverse(sector, len(d), solver, cache=verify) as solve:
        print(
            "Interface DOFs, setup seconds",
            len(np.unique(sector.t1.nonzero()[1])),
            clock() - start,
            flush=True,
        )
        if verify and patterns:
            material_timing.derivative(sector, groups, u0, len(d), solver, solve)
        states = rebalance(sector, groups, u0, d, solve, patterns=patterns, check_blade=verify)
        if modes:
            response(
                path,
                groups,
                sector,
                d,
                states,
                solver,
                modes,
                solve=solve if verify else None,
                enrich=enrich,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=td45.DEFAULT)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument(
        "--modes", type=int, default=0, help="Optional response comparison, 2 to 18 per wave"
    )
    parser.add_argument(
        "--patterns",
        type=int,
        default=0,
        help="Time this many static tip shifts. With --verify also time the derivative solvers",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check balanced dynamics in physical coordinates (requires --modes)",
    )
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Compare material directions at fixed rank (requires --verify)",
    )
    args = parser.parse_args()
    study(
        args.file,
        args.solver,
        modes=args.modes,
        patterns=args.patterns,
        verify=args.verify,
        enrich=args.enrich,
    )
