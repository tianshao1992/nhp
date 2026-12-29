"""Bridge adjacent harmonic orders by continuously activating the last receptance.

Keep the last force harmonic even at zero compliance. This is a numerical
family between two Galerkin systems, not a family of physical experiments.
Use only for the single TD-13 contact law and an unforced added harmonic.
"""

import argparse
import csv
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from nhp.analysis.contact_cycle import _inspect
from nhp.harmonic.receptance import _pairs
from nhp.local import SolverError
from research.mistuning import impeller_h97 as run
from research.mistuning import impeller_joint as joint
from research.mistuning.impeller_arc import ArcPoint, StiffnessArc
from research.mistuning.impeller_stiffness import force_tail, path


@dataclass(frozen=True)
class Step:
    """Attempt from the last accepted point, including retries and the final reduction."""

    scale: float
    point: ArcPoint | None
    correction_ratio: float | None = None
    failure: str = ""


class OrderLink:
    """Link H−1 and H at fixed ky. Interpolate the highest physical flexibility only."""

    def __init__(self, ports, order, ky, preload=0.0):
        if not (type(order) is int and 2 <= order < len(ports.free)):
            raise ValueError("Require two adjacent prepared positive orders")
        if not (0 < ky < np.inf and 0 <= preload < np.inf):
            raise ValueError("Require positive stiffness and nonnegative preload")
        n = len(ports.mass)
        if (
            not (n and 0 < ports.hz < np.inf)
            or ports.p.shape != (2, 2 * n)
            or ports.free.shape != (len(ports.free), 2 * n)
            or ports.flex.shape != (*ports.free.shape, 2)
            or not np.isfinite(ports.p).all()
            or not np.isfinite(ports.free[: order + 1]).all()
            or not np.isfinite(ports.flex[: order + 1]).all()
            or np.shape(ports.mass) != (n,)
            or not np.isfinite(ports.mass).all()
            or np.any(ports.mass < 0)
        ):
            raise ValueError("Invalid prepared port dimensions, frequency or values")
        if np.any(ports.free[order]):
            raise ValueError("The added harmonic must be unforced")
        self.ports = ports
        self.order = order
        self.ky = ky
        self.preload = preload

    def arc(self, scale):
        if not 0 <= scale <= 1:
            raise ValueError("Expected a fraction from zero to one")
        flex = self.ports.flex[: self.order + 1].copy()
        flex[-1] *= scale
        port = replace(self.ports, flex=flex, free=self.ports.free[: self.order + 1])
        return StiffnessArc(port, self.order, self.preload, scale=0.018)

    def tangent(self, arc, point):
        """Implicit displacement derivative per unit change of highest-order gain."""
        arc._check(point)
        if (
            arc.order != self.order
            or arc.preload != self.preload
            or point.ky != self.ky
            or arc.ports.p is not self.ports.p
        ):
            raise ValueError("Point and arc must belong to this order, port and law")
        eq = arc._equation(self.ky)
        q, r, _ = point.solution
        column = np.zeros_like(q)
        column[-1] = 1e6 * self.ports.p @ self.ports.flex[self.order] @ r[-1]
        return eq.phasor(eq.factor(_pairs(q))(-_pairs(column)))

    def _lower(self, high):
        q, r, _ = high.solution
        if np.max(abs(q[-1])) > 1e-9:
            raise ArithmeticError("Highest harmonic still active at zero compliance")
        arc = StiffnessArc(self.ports, self.order - 1, self.preload, scale=0.018)
        lower = run._correct(arc, self.ky, q[:-1].copy(), 1)
        if (
            np.max(abs(q[:-1] - lower.solution[0])) > 1e-7
            or np.max(abs(r[:-1] - lower.solution[1])) > 1e-6
        ):
            raise ArithmeticError("Re-solving at the lower order changed retained coefficients")
        joint.check_history(arc._law(self.ky), q[:-1], lower.solution[0])
        return lower

    def walk(self, seed, *, limit=300, max_step=0.25, floor=1e-8, tolerance=0.5, predict=True):
        """Input H−1 goes up, input H goes down. The final point has the target order.

        Every rejection is yielded with point=None, then the last accepted state
        is retried. Exhaustion raises even if an intermediate state was balanced.
        With predict=False, Newton starts at the previous motion. The error
        measure still uses the tangent, isolating the change of initial guess.
        Consume the whole iterator before declaring success.
        """
        q = np.array(seed, dtype=complex, copy=True)
        if (
            q.shape not in ((self.order, 2), (self.order + 1, 2))
            or not np.isfinite(q).all()
            or q[0].imag.any()
        ):
            raise ValueError("Require finite adjacent-order coefficients and real DC")
        if not (
            type(predict) is bool
            and type(limit) is int
            and limit > 0
            and 0 < floor <= max_step <= 1
            and 0 < tolerance <= 1
        ):
            raise ValueError("Check attempt budget, gain step bounds and correction tolerance")
        up = len(q) == self.order
        if up:
            q = np.vstack((q, np.zeros((1, 2), complex)))
        value, target = (0.0, 1.0) if up else (1.0, 0.0)
        arc = self.arc(value)
        point = run._correct(arc, self.ky, q.copy(), 1)
        if np.max(abs(point.solution[0] - q)) > 1e-7:
            raise ArithmeticError("Provide an already balanced starting displacement")
        joint.check_history(arc._law(self.ky), q, point.solution[0])
        yield Step(value, point)
        ds = min(max_step, max(0.005, floor)) if up else max_step
        tangent = None
        for _ in range(limit):
            if tangent is None:
                tangent = self.tangent(arc, point)
            trial = min(1.0, value + ds) if up else max(0.0, value - ds)
            if trial == value:
                raise ArithmeticError("Gain step below floating-point resolution")
            delta = tangent * (trial - value)
            predicted = point.solution[0] + delta
            ratio = None
            try:
                candidate = self.arc(trial)
                guess = predicted if predict else point.solution[0]
                corrected = run._correct(candidate, self.ky, guess.copy(), 1)
                ratio = np.linalg.norm(corrected.solution[0] - predicted) / max(
                    np.linalg.norm(delta), 1e-8
                )
                if not ratio <= tolerance:
                    raise ArithmeticError("Large relative correction")
                if trial == 0.0:
                    corrected = self._lower(corrected)
            except (ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
                yield Step(trial, None, ratio, str(exc))
                ds = 0.5 * abs(trial - value)
                if ds < floor:
                    raise ArithmeticError("Gain step floor reached") from exc
                continue
            yield Step(trial, corrected, ratio)
            if trial == target:
                return
            factor = 1.45 if ratio < tolerance * 0.35 else 0.77 if ratio > tolerance * 0.88 else 1.0
            ds = min(max_step, max(floor, abs(trial - value) * factor))
            arc, point, value, tangent = candidate, corrected, trial, None
        raise ArithmeticError("Gain attempt budget exhausted")


def monotone(ports, order):
    """Independently start from low stiffness at H96, with the 25 original targets."""
    targets = 5 * np.logspace(0, 6, 25)
    arc = StiffnessArc(ports, order, 0.0, scale=0.018)
    point = None
    done = set()
    for trial in path(ports, order, 0.0, targets, mode="predict"):
        if trial.solution is None:
            print("rejected approach", trial.ky, trial.failure, flush=True)
        elif trial.ky in targets:
            done.add(trial.ky)
            solution = ports.polish(arc._law(trial.ky), trial.solution)
            point = arc.start(trial.ky, solution)
            run._report(arc, "target", point)
    if point is None or done != set(targets) or point.ky != targets[-1]:
        raise ArithmeticError("Incomplete independent lower-order sequence")
    return point


def _record(link, label, attempt, predict):
    point = attempt.point
    row = dict(
        leg=label,
        predict=predict,
        gain=attempt.scale,
        correction_ratio=attempt.correction_ratio,
        accepted=point is not None,
        reason=attempt.failure,
        ky_N_per_um=link.ky,
        order=None,
        events=None,
        axial_um=None,
        peak_N=None,
        loss_uJ=None,
        tail_ratio=None,
        motion_error_um=None,
        force_error_N=None,
    )
    if point is not None:
        q, r, y = point.solution
        arc = StiffnessArc(link.ports, len(q) - 1, link.preload, scale=0.018)
        cycle, events = _inspect(arc._law(link.ky), q, matrix_free=True)
        row.update(
            order=len(q) - 1,
            events=len(events),
            axial_um=1e6 * abs(y[1, 0]),
            peak_N=cycle.normal_peak,
            loss_uJ=cycle.loss,
            tail_ratio=force_tail(cycle, r),
            motion_error_um=point.motion_error,
            force_error_N=point.force_error,
        )
    return row


def roundtrip(link, source, *, predict=True, stream=None):
    """Trace both directions, preserving incomplete attempts on failure.

    A CSV contains the attempt history only. Acceptance of the complete
    return additionally requires the final displacement, force and switch checks.
    """
    if source.ky != link.ky:
        raise ValueError("Source and link require identical stiffness")
    original, force, _ = source.solution
    seed = original
    writer = None
    for label in ("outward", "return"):
        for attempt in link.walk(seed, predict=predict):
            row = _record(link, label, attempt, predict)
            if stream is not None:
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            print(row, flush=True)
            if attempt.point is not None:
                last = attempt.point
        seed = last.solution[0]
    dq = np.max(abs(seed - original))
    dr = np.max(abs(last.solution[1] - force))
    if not (dq <= 1e-7 and dr <= 1e-6):
        raise ArithmeticError("Transfer did not return to the starting root")
    arc = StiffnessArc(link.ports, len(seed) - 1, link.preload, scale=0.018)
    joint.check_history(arc._law(link.ky), original, seed)
    print("return differences in um and N", dq, dr)
    return dq, dr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="TD-13 fields through H97")
    parser.add_argument("--start", choices=("lower", "upper"), default="lower")
    parser.add_argument(
        "--no-predict",
        action="store_true",
        help="Start Newton at the previous accepted displacement",
    )
    parser.add_argument("--csv", type=Path, help="New file for all accepted steps and retries")
    args = parser.parse_args()
    fields = (joint.field(args.directory, 2963.0, h) for h in range(98))
    mass = np.zeros(13)
    mass[0] = 1e-3
    ports = joint.Ports.from_fields(fields, 2963.0, mass)
    point = monotone(ports, 96) if args.start == "lower" else run.explore(ports)[-1]
    output = args.csv.open("x", encoding="utf-8", newline="") if args.csv else nullcontext()
    with output as stream:
        roundtrip(OrderLink(ports, 97, 5e6), point, predict=not args.no_predict, stream=stream)


if __name__ == "__main__":
    main()
