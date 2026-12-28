"""同频截面逐根核查 / Count distinct HB states and check their conditional spectra."""

import argparse
from pathlib import Path

import numpy as np

from nhp.continuation.section import Section
from research.mistuning.contact import SCATTER, Structure
from research.mistuning.contact_path import ShroudBranch
from research.mistuning.contact_return import Basis, EventMismatch, changed_joints, newmark


def intersections(paths, hz, order, *, atol=1e-6):
    """Read contact_path outputs, keep the first copy of each full coefficient vector."""
    key = str(float(hz))
    seen = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            group = data[key]
        for row, z in enumerate(group):
            if (
                z.shape != (32 * (order + 1) + 1,)
                or not np.isfinite(z).all()
                or abs(3260 + 3 * z[-1] - hz) > 1e-7
            ):
                raise ValueError("Section frequency, scaling or harmonic order mismatch")
            if any(np.linalg.norm(z[:-1] - q) <= atol for q in seen):
                continue
            seen.append(z[:-1])
            yield Path(path).stem, row, z


def match(reference, index, replay):
    """Reject a branch change before counting the replay. Units are µm."""
    distances = np.linalg.norm(reference - replay.ravel(), axis=1)
    other = np.delete(distances, index).min(initial=np.inf)
    if not distances[index] < other:
        raise ArithmeticError("Another HB state is at least as close as the initial one")
    return distances[index], other


def replay_sequence(cycle, orbit, steps, order, *, max_steps=None):
    """After a missed event, require two consecutive matching grids from the same state."""
    limit = steps if max_steps is None else max_steps
    if not 16 <= steps <= limit:
        raise ValueError("Expected 16 <= steps <= max_steps")
    required = 1
    while steps <= limit:
        replay = newmark(cycle, orbit.initial, steps, order=order)
        changed = changed_joints(orbit, replay)
        if changed:
            print("Newmark-mismatch", steps, "joints", changed, flush=True)
            required = 2
        else:
            required -= 1
            if not required:
                return steps, replay
            print("Newmark-confirm", steps, "one matching grid", flush=True)
        steps *= 2
    raise EventMismatch(f"Newmark event sequence unconfirmed within {limit} steps")


def inventory(model, paths, hz, order, modes, *, steps=0, max_steps=None, extrema=False):
    """Check HB balance, shoot from each state, and retain failures by input row."""
    if (steps and steps < 16) or (max_steps is not None and not 16 <= steps <= max_steps):
        raise ValueError("Set --newmark >= 16 and --max-steps >= --newmark for refinement")
    roots = list(intersections(paths, hz, order))
    if not roots:
        raise ValueError("No intersections at the requested frequency")
    reference = np.stack([z[:-1] for _, _, z in roots])
    branch = ShroudBranch.build(model, order)
    full = model.condense(hz, order)
    print("distinct HB roots", len(roots))
    for name, row, z in roots:
        state = Section(z, np.zeros_like(z), 0, 0)
        check = branch.verify(state, full)
        print("FE", name, row, check.relative_residual, check.work_error)
    base = Basis(model, max(208, max(modes)))
    failed = 0
    for count in modes:
        m = base.project(count)
        for i, (name, row, z) in enumerate(roots):
            q = z[:-1].reshape(branch.shape)
            try:
                cycle, initial = m.initial(hz, branch.preload, q, fixed_stick=True)
                shot = cycle.shoot(initial, tol=2e-12, extrema=extrema)
                spectrum = np.linalg.eigvals(shot.transverse)
                sticky = tuple(j + 1 for j in shot.fixed_stick)
                full_spectrum = np.linalg.eigvals(shot.matrix) if sticky else spectrum
                neutral = int(np.count_nonzero(abs(full_spectrum - 1) < 1e-7))
                if neutral < len(sticky):
                    raise ArithmeticError("A permanent memory direction was lost")
                print(
                    "return",
                    count,
                    name,
                    row,
                    "fixed",
                    sticky,
                    "neutral",
                    neutral,
                    "rho",
                    max(abs(full_spectrum)),
                    "conditional",
                    max(abs(spectrum)),
                    "outside",
                    int(np.count_nonzero(abs(spectrum) > 1 + 1e-7)),
                    "residual",
                    shot.error,
                    flush=True,
                )
                if steps:
                    used, replay = replay_sequence(
                        cycle, shot.orbit, steps, order, max_steps=max_steps
                    )
                    print(
                        "Newmark",
                        used,
                        max(abs(replay.end - shot.orbit.initial)),
                        replay.work_error,
                        "max opening error",
                        max(abs(replay.opening - shot.open_fraction)),
                        "own, next [µm]",
                        *match(reference, i, replay.coefficients),
                    )
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                failed += 1
                print("failed", count, name, row, exc, flush=True)
    if failed:
        raise ArithmeticError(f"{failed} checks on the supplied sections failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--hz", type=float, default=3228.0)
    parser.add_argument("--order", type=int, default=15)
    parser.add_argument("--modes", type=int, nargs="+", default=[48, 96])
    parser.add_argument("--newmark", type=int, default=0)
    parser.add_argument(
        "--max-steps", type=int, help="Allow doubling only when the replay misses an event"
    )
    parser.add_argument("--extrema", action="store_true", help="Locate bracketed normal extrema")
    args = parser.parse_args()
    inventory(
        Structure(SCATTER),
        args.paths,
        args.hz,
        args.order,
        args.modes,
        steps=args.newmark,
        max_steps=args.max_steps,
        extrema=args.extrema,
    )
