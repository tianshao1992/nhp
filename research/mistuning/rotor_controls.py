"""TD-45 逐项对照 / Same frequencies, geometry, mode basis and mistuning pattern."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from nhp.fem.mistuning import sweep
from research.full_annulus import td45
from research.mistuning import (
    aero,
    prestress,
    rotor67,
    rotor_mapping,
    rotor_reference,
    rotor_steady,
    rotor_transfer,
)
from research.mistuning.reduction import reduce
from research.mistuning.rotating import EO, LOSS


def component_modes(stiffness, mass, inside, root, solver):
    """Two clamped modes and the static root Schur complement. No global condensation."""
    k = stiffness[inside][:, inside].tocsr()
    m = mass[inside][:, inside].tocsr()
    coupling = stiffness[inside][:, root]
    with prestress.factor(k, solver) as solve:
        inv = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
        lam, v = eigsh(k, 2, M=m, sigma=0, OPinv=inv, v0=np.ones(len(inside)), tol=1e-10)
        schur = stiffness[root][:, root].toarray() - coupling.T @ solve(coupling.toarray())
    if not (lam[0] > 0 and np.linalg.norm(k @ v - (m @ v) * lam) < 1e-7 * np.linalg.norm(k @ v)):
        raise ArithmeticError("Unresolved fixed-interface modes")
    np.testing.assert_allclose(v.T @ (m @ v), np.eye(2), atol=1e-8)
    # 根部反力行不可丢弃 / q = Λ⁻¹ φᵀ K u excludes constraint-mode motion.
    coordinates = (stiffness[:, inside] @ v).T / lam[:, None]
    return lam, coordinates, (schur + schur.T) * 0.5


def cmm_energy(part, free, root, components):
    """Component-mode mistuning, retaining both interface and modal strain energies."""
    lam, coords, schur = components
    participation, interface = [], []
    for wave, v in enumerate(free):
        psi = part.trace(wave, len(free)) @ v
        participation.append(coords @ psi)
        interface.append(psi[root])
    q, z = map(np.hstack, (participation, interface))
    return q.conj().T @ (lam[:, None] * q) + z.conj().T @ (schur @ z)


def timing(path):
    """Time only construction of the two sparse pressure interpolators."""
    x, _, _, _, panels, samples, _, _ = rotor67.inputs(path)
    with ZipFile(path) as archive:
        induced, _ = aero._pressures(archive)
    center, _ = rotor_mapping.panels(x, panels)
    times = {False: [], True: []}
    for rep in range(6):
        out = {}
        for staged in (False, True) if rep % 2 == 0 else (True, False):
            start = perf_counter()
            out[staged] = [
                rotor_mapping.interpolation(src, center, staged=staged)
                for src in (samples[:, :3], induced)
            ]
            if rep:
                times[staged].append(perf_counter() - start)
        for a, b in zip(out[False], out[True], strict=True):
            if (a - b).nnz:
                raise ArithmeticError("Staged search changed interpolation weights")
    print("Uncovered EO / ND faces", [np.sum(m.getnnz(1) == 0) for m in out[True]])
    for staged, t in times.items():
        print("staged", staged, "seconds min / median / max", np.percentile(t, [0, 50, 100]))


def report(tag, basis, d, feedback, ref, *, direct=False):
    """Official 50-point grid. With --reference, also compare both figures."""
    mistuned = feedback is not None
    freq = rotor_reference.frequency(mistuned)
    system = basis.system(d if mistuned else 0 * d, EO)
    y = sweep(*system, freq, LOSS, feedback=feedback)
    i, j = np.unravel_index(abs(y).argmax(), y.shape)
    row = abs(y[18 if mistuned else 17])
    print(
        tag,
        "mistuned" if mistuned else "tuned",
        "max [Hz, µm, blade]",
        freq[i],
        1e6 * abs(y[i, j]),
        j + 1 if mistuned else "all",
        "522.76 Hz [µm, blade]",
        1e6 * row.max(),
        1 + row.argmax() if mistuned else "all",
        flush=True,
    )
    if ref:
        print(rotor_reference.compare(ref[mistuned], freq, y))
    if direct:
        truth = sweep(*system, freq, LOSS, feedback=feedback, direct=True)
        rel = np.linalg.norm(y - truth) / np.linalg.norm(truth)
        print("Relative complex difference vs direct", rel)
        if not rel < 1e-7:
            raise ArithmeticError("Reduced pole expansion failed direct check")
    return y


def study(path, solver, *, reference=False, blocks=4):
    """Compare one change at a time. Vendor images never enter the operators."""
    sector, d = rotor_steady.operating_point(path, solver=solver)
    standalone = aero.study(path, solver=solver)
    x, cells, faces, _, panels, samples, _, _ = rotor67.inputs(path)
    mb, inside, root = rotor_transfer._blade(x, cells, faces)
    force, coef = rotor_transfer._loads(path, x, panels, samples, standalone.mode)
    rotating = rotor_transfer.blade_perturbation(sector.blade, mb, aero.SPEED)
    components = component_modes(rotating, mb, inside, root, solver)
    print("Fixed root [Hz]", np.sqrt(components[0]) / (2 * np.pi))
    baseline, free = reduce(sector, len(d), solver=solver, steps=blocks)
    # 保持同一个 Ritz 基 / Only the EO wave is driven in this comparison.
    drive = baseline.drive.copy()
    drive[EO] = (sector.trace(EO, len(d)) @ free[EO]).conj().T @ force
    mapped = replace(baseline, drive=drive)
    lifted = [sector.trace(j, len(d)) @ v for j, v in enumerate(free)]
    spin = type(baseline).project(baseline.lam, lifted, rotating, force, sector.tip)
    del lifted
    np.testing.assert_allclose(spin.drive[EO], drive[EO], rtol=1e-9, atol=1e-10)
    cmm = replace(spin, blade=cmm_energy(sector, free, root, components))
    old = standalone.project(sector, free)
    cold = aero.Feedback(coef, standalone.coordinate).project(sector, free)
    hot = aero.Feedback(coef, components[1][0]).project(sector, free)
    ref = None
    if reference:
        ref = [rotor_reference.read(case) for case in (False, True)]
        official = aero.reference()
        for a in (standalone.coefficients, coef):
            print("Fig. 45.21 relative L2", np.linalg.norm(a - official) / np.linalg.norm(official))
    for name, basis in (("original", baseline), ("centroid", mapped)):
        report(name, basis, d, None, ref)
    for name, basis, term in (
        ("original", baseline, old),
        ("induced only", baseline, cold),
        ("EO only", mapped, old),
        ("both loads", mapped, cold),
        ("spin", spin, cold),
        ("spin + hot", spin, hot),
        ("two-mode CMM + hot", cmm, hot),
    ):
        report(name, basis, d, term, ref, direct=basis is spin and term is hot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=td45.DEFAULT)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--reference", action="store_true", help="Read official figures online")
    parser.add_argument(
        "--timing", action="store_true", help="Benchmark pressure interpolation only"
    )
    args = parser.parse_args()
    if args.timing:
        timing(args.file)
    else:
        study(args.file, args.solver, reference=args.reference, blocks=args.blocks)
