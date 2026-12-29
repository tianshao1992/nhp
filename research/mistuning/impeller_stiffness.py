"""TD-13 支座刚度 / Logarithmic continuation with explicit rejected attempts."""

import argparse
from dataclasses import dataclass
from math import isfinite, log10, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from nhp.analysis import contact_cycle
from nhp.forces import Friction
from nhp.harmonic import newton_seed
from nhp.local import SolverError
from research.mistuning import impeller_joint as joint

MODES = ("direct", "fixed", "adaptive", "stick", "predict")


@dataclass
class Attempt:
    ky: float
    start: str
    seconds: float
    solution: tuple | None
    failure: str = ""
    polish_seconds: float = 0.0


def path(ports, order, preload, targets, *, mode="adaptive", min_step=1 / 64, polish=False):
    """Yield all trials in order, including rejected trials and intermediate points.

    Direct starts from free motion at each target. Fixed reuses the last accepted
    response. Adaptive bisects a failed log step. Stick also tries the closed-form
    history where admissible. Predict preserves the normal trial force before
    one Newton step and retries from the last accepted state on failure.
    With polish, a rejected recovery cannot seed the
    next step. Only direct mode continues past an unresolved target.
    """
    targets = tuple(float(k) for k in targets)
    if (
        not targets
        or not all(0 < k < np.inf for k in targets)
        or not all(a < b for a, b in zip(targets, targets[1:]))
        or not 0 <= preload < np.inf
        or not 0 < min_step < np.inf
        or mode not in MODES
        or not 1 <= order < len(ports.free)
    ):
        raise ValueError("Check preload, increasing stiffness targets, order, mode and step")
    pending = list(reversed(targets))
    previous = seed = None
    retry = False
    while pending:
        k = pending.pop()
        law = Friction((0, 1), 1.0, k, preload, 0.3, integration="event")
        initial = seed
        start = "free" if seed is None else "previous"
        t = perf_counter()
        if mode == "stick":
            limit, _, q0, q1 = joint.permanent_stick(ports, ky=k)
            if preload > limit + 1e-7:
                start = "stick"
                initial = np.zeros((order + 1, 2), complex)
                initial[:2] = q0, q1
        solved = None
        try:
            # 每一步仍解完整方程 / Keep the original event law and tolerances.
            if mode == "predict" and seed is not None and not retry:
                start = "predict"
                # p + k_new d*_n = p + k_old d_n at every phase.
                scaled = seed.copy()
                scaled[:, 1] *= previous / k
                initial = newton_seed(
                    1e6 * (ports.p @ ports.flex[: order + 1]),
                    1e6 * (ports.free[: order + 1] @ ports.p.T),
                    law,
                    joint.configuration(order, "analytic"),
                    scaled,
                )
            result = ports.solve(law, order, seed=initial)
            solved = perf_counter()
            if polish:
                result = ports.polish(law, result)
        except (SolverError, ArithmeticError) as exc:
            end = perf_counter()
            reason = str(exc) or type(exc).__name__
            if solved is None:
                yield Attempt(k, start, end - t, None, reason)
            else:
                yield Attempt(
                    k, start, solved - t, None, f"force correction: {reason}", end - solved
                )
            retry = start == "predict"
            if retry:
                pending.append(k)
                continue
            if mode == "direct":
                continue
            if previous is None or mode == "fixed":
                return
            if log10(k) - log10(previous) < 2 * min_step - 1e-13:
                return
            middle = sqrt(k) * sqrt(previous)
            if not previous < middle < k:
                return
            pending.extend((k, middle))
        else:
            retry = False
            if mode != "direct":
                previous, seed = k, result[0]
            duration = perf_counter() - solved if polish else 0.0
            yield Attempt(k, start, solved - t, result, polish_seconds=duration)


def force_tail(cycle, reaction):
    """Force outside H relative to incremental RMS, including the shifted DC component."""
    tail = np.hypot(cycle.normal_tail_rms, cycle.shear_tail_rms)
    retained = np.hypot(np.linalg.norm(reaction[0]), np.linalg.norm(reaction[1:]) / sqrt(2))
    total = np.hypot(retained, tail)
    return tail / total if total else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--order", type=int, default=15)
    parser.add_argument("--preload", type=float, nargs="+", default=[0, 1.5, 4, 10, 40])
    parser.add_argument("--mode", choices=MODES, default="adaptive")
    parser.add_argument(
        "--polish", action="store_true", help="Recheck accepted solutions in force coordinates"
    )
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument(
        "--verify-final",
        action="store_true",
        help="Recover all FE harmonics at the last requested stiffness per preload",
    )
    parser.add_argument("--samples", type=int, default=65536)
    parser.add_argument("--substeps", type=int, default=4, help="Requested intervals per decade")
    args = parser.parse_args()
    h = args.order
    if h < 1 or args.samples < 2 * (h + 1) + 1 or args.substeps < 1:
        parser.error("Check order, time grid and substeps")
    mass = np.zeros(joint.td.SECTORS)
    mass[0] = 0.001
    fields = (joint.field(args.directory, 2963.0, j) for j in range(h + 1))
    ports = joint.Ports.from_fields(fields, 2963.0, mass)
    if args.verify_final:
        part, rows = joint.structure(args.solver)
    targets = 5 * np.logspace(0, 6, 6 * args.substeps + 1)
    incomplete = []
    print(
        "H preload_N ky_N_per_um start solve_s axial_um open work_uJ peak_N event_tail replay_N sampled_tail polish_s"
    )
    for p in args.preload:
        accepted = set()
        for trial in path(ports, h, p, targets, mode=args.mode, polish=args.polish):
            prefix = (h, p, trial.ky, trial.start, trial.seconds)
            if trial.solution is None:
                print(*prefix, "rejected", trial.failure, trial.polish_seconds, flush=True)
                continue
            q, r, y = trial.solution
            law = Friction((0, 1), 1.0, trial.ky, p, 0.3, integration="event")
            check = joint.sampled_check(law, q, r, args.samples)
            if not all(isfinite(t) for t in check):
                raise ArithmeticError("Nonfinite replay")
            cycle = contact_cycle(law, q)
            print(
                *prefix,
                1e6 * abs(y[1, 0]),
                cycle.open_fraction,
                cycle.loss,
                cycle.normal_peak,
                force_tail(cycle, r),
                *check,
                trial.polish_seconds,
                flush=True,
            )
            if args.verify_final and trial.ky == targets[-1]:
                fields = (joint.field(args.directory, 2963.0, j, full=True) for j in range(h + 1))
                try:
                    metrics = joint.verify(part, rows, ports, law, (q, r, y), fields)
                except ArithmeticError as exc:
                    print(*prefix, "field rejected", exc, flush=True)
                    continue
                print(
                    "FE, energy, force, input, structure, friction, pressure", *metrics, flush=True
                )
            accepted.add(trial.ky)
        incomplete.extend((p, k) for k in targets if k not in accepted)
    if incomplete:
        raise SystemExit(f"Unresolved (preload, stiffness): {incomplete}")


if __name__ == "__main__":
    main()
