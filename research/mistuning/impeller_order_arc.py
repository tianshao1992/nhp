"""Follow a gain fold at fixed stiffness between adjacent TD-13 orders.

Only the highest harmonic compliance is scaled. The stable or unstable nature
of physical time evolution cannot be inferred from this auxiliary curve.
"""

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nhp.harmonic.receptance import _pairs
from nhp.local import SolverError
from research.mistuning import impeller_h97 as run
from research.mistuning import impeller_joint as joint
from research.mistuning.impeller_arc import ArcPoint, _linear
from research.mistuning.impeller_transfer import OrderLink, Step, _record, monotone, roundtrip


@dataclass(frozen=True, eq=False)
class GainPoint:
    """Verified state and oriented unit tangent in (motion, scale * gain)."""

    gain: float
    equilibrium: ArcPoint
    direction: np.ndarray
    _owner: object = field(repr=False)


class GainArc:
    """Pseudo-arclength with motion and reaction corrections on a common section.

    scale specifies how many micrometres count as one unit of gain.
    Keep the original link and its operators fixed throughout continuation.
    """

    def __init__(self, link, *, scale=1.0):
        if not 0 < scale < np.inf:
            raise ValueError("Expected a positive finite gain scale")
        self.link = link
        self.scale = scale
        self._owner = object()
        self._block = link.arc(1.0)._equation(link.ky).blocks[-1].copy()

    def _state(self, coordinate):
        gain = coordinate / self.scale
        if not 0 <= gain <= 1:
            raise ArithmeticError("Gain outside the prepared interval")
        arc = self.link.arc(gain)
        return arc, arc._equation(self.link.ky)

    def _column(self, reaction):
        # d(G r)/d(scale * gain) at fixed force. No division by gain at zero.
        out = np.zeros_like(reaction)
        out[-4:] = self._block @ reaction[-4:] / self.scale
        return out

    def _motion_jac(self, eq, x):
        return np.column_stack((eq.jacobian(x), self._column(eq.reaction(x))))

    def _accept(self, gain, result, equation, normal):
        x = _pairs(result.solution[0])
        jac = self._motion_jac(equation, x)
        t = _linear(jac, normal, np.r_[np.zeros_like(x), 1.0])
        length = np.linalg.norm(t)
        if not 0 < length < np.inf:
            raise ArithmeticError("Invalid gain tangent")
        t /= length
        t.flags.writeable = False
        return GainPoint(gain, result, t, self._owner)

    def _check(self, point):
        if point._owner is not self._owner:
            raise ValueError("Point from another gain arc")

    def start(self, gain, q, *, sign=1):
        """Start from a verified upper-dimensional motion away from the fold."""
        q = np.asarray(q, dtype=complex)
        if (
            sign not in (-1, 1)
            or not 0 <= gain <= 1
            or q.shape != (self.link.order + 1, 2)
            or not np.isfinite(q).all()
            or q[0].imag.any()
        ):
            raise ValueError("Check gain, direction, motion and real DC")
        arc, eq = self._state(self.scale * gain)
        result = run._correct(arc, self.link.ky, q.copy(), 1)
        if np.max(abs(result.solution[0] - q)) > 1e-7:
            raise ArithmeticError("Provide a balanced source for the gain arc")
        joint.check_history(arc._law(self.link.ky), q, result.solution[0])
        return self._accept(gain, result, eq, np.r_[np.zeros(2 * q.size), sign])

    def _motion(self, predictor, normal, ds):
        z = predictor.copy()
        for _ in range(16):
            _, eq = self._state(z[-1])
            x = z[:-1]
            residual = eq.residual(x)
            gap = normal @ (z - predictor)
            update = _linear(self._motion_jac(eq, x), normal, np.r_[residual, gap])
            if max(np.max(abs(update)), np.max(abs(residual))) < 1e-9 and abs(gap) < 1e-11:
                return z, eq.reaction(x).copy()
            z -= update
            if np.linalg.norm(z - predictor) > 1.1 * ds:
                raise ArithmeticError("Gain correction left the local section")
        raise ArithmeticError("Gain motion iterations exhausted")

    def _force_system(self, eq, x, r, normal):
        """Differentiate r-F(g-G r) and the same section, now in (r, scale * gain)."""
        matrix = eq.jacobian(x, right=True)
        matrix[:, 2:4] = 0.0
        matrix[2, 2] = matrix[3, 3] = 1.0
        derivative = eq.aft.get_jacobian().detach().numpy().reshape(x.size, x.size)
        c = self._column(r)
        row = -(normal[:-1].reshape(-1, 1, 4) @ eq.blocks).ravel()
        row[2:4] = 0.0
        return np.column_stack((matrix, derivative @ c)), np.r_[row, normal[-1] - normal[:-1] @ c]

    def _polish(self, predictor, normal, s, r):
        for _ in range(15):
            arc, eq = self._state(s)
            x = eq.free - (eq.blocks @ r.reshape(-1, 4, 1)).ravel()
            x[2:4] = 0.0
            residual = r - eq.reaction(x)
            z = np.r_[x, s]
            gap = normal @ (z - predictor)
            if (
                np.max(abs(residual)) < 1e-8
                and np.max(abs(eq.residual(x))) < 1e-9
                and abs(gap) < 1e-11
            ):
                return arc, eq, z, arc.ports._recover(eq.phasor(x), eq.phasor(r))
            jac, row = self._force_system(eq, x, r, normal)
            delta = _linear(jac, row, np.r_[residual, gap])
            r -= delta[:-1]
            s -= delta[-1]
        raise ArithmeticError("Gain reaction iterations exhausted")

    def advance(self, point, ds):
        """Take one oriented step of length ds in µm. A refusal leaves point unchanged."""
        self._check(point)
        if not 0 < ds < np.inf:
            raise ValueError("Expected a positive finite step")
        t = point.direction
        seed = np.r_[_pairs(point.equilibrium.solution[0]), self.scale * point.gain] + ds * t
        trial, r = self._motion(seed, t, ds)
        arc, eq, z, solution = self._polish(seed, t, trial[-1], r)
        if np.linalg.norm(z - seed) > 0.5 * ds or np.max(abs(z - trial)) > 1e-7:
            raise ArithmeticError("Large transverse correction on gain arc")
        joint.check_history(arc._law(self.link.ky), eq.phasor(trial[:-1]), solution[0])
        result = arc.start(self.link.ky, solution)
        new = self._accept(z[-1] / self.scale, result, eq, t)
        if new.direction @ t < 0.5:
            raise ArithmeticError("Refine near a sharp gain turn")
        return new

    def lower(self, point):
        """Locally return to zero gain, then re-solve at H-1 without the last force row."""
        self._check(point)
        if point.direction[-1] >= 0 or not 0 < point.gain <= 1e-6:
            raise ValueError("Approach zero gain on a decreasing segment")
        ds = -point.gain * self.scale / point.direction[-1]
        if ds > 1e-4:
            raise ArithmeticError("Approach the zero-gain section more closely")
        trial = _pairs(point.equilibrium.solution[0]) + ds * point.direction[:-1]
        arc, eq = self._state(0.0)
        result = run._correct(arc, self.link.ky, eq.phasor(trial), 1)
        if np.linalg.norm(_pairs(result.solution[0]) - trial) > 0.5 * ds:
            raise ArithmeticError("Large zero-gain correction")
        return self.link._lower(result)


def trace(link, source, *, max_step=0.00015, budget=480):
    """TD-13 pilot. Yield all recorded attempts, then the distinct H97 root at zero gain.

    An incomplete sequence or a different event topology raises. Intermediate
    gain values are auxiliary equilibria, never a solved physical H98 case.
    """
    if not (
        link.order == 98
        and link.ky == source.ky == 5e6
        and link.preload == 0
        and source.solution[0].shape == (98, 2)
        and 1e-9 < max_step <= 1.5e-4
        and type(budget) is int
        and budget > 0
    ):
        raise ValueError("Check H97 starting state, prescribed law and step bounds")
    if _record(link, "source", Step(0.0, source), True)["events"] != 42:
        raise ArithmeticError("Unexpected incoming contact history")
    for attempt in link.walk(source.solution[0]):
        yield "approach", attempt, None
        if attempt.point is not None and attempt.scale > 0.00264:
            if attempt.scale >= 0.00271:
                raise ArithmeticError("Refine the gain-arc entrance")
            break
    else:
        raise ArithmeticError("Did not reach the gain-arc entrance")
    arc = GainArc(link)
    current = arc.start(attempt.scale, attempt.point.solution[0])
    ds = max_step * 0.2
    turned = False
    for _ in range(budget):
        slope = current.direction[-1] / arc.scale
        yield "arc", Step(current.gain, current.equilibrium), slope
        if turned and current.gain <= 1e-6 and slope < 0:
            try:
                end = arc.lower(current)
            except (ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
                yield "section", Step(0.0, None, failure=str(exc)), None
            else:
                if np.max(abs(end.solution[0] - source.solution[0])) < 1e-4:
                    raise ArithmeticError("Did not reach a distinct root")
                row = _record(link, "section", Step(0.0, end), True)
                if row["events"] != 26:
                    raise ArithmeticError("Unexpected outgoing contact history")
                yield "section", Step(0.0, end), None
                return
        if slope < 0:
            ds = min(ds, -0.45 * current.gain / slope)
        while True:
            if ds < 1e-9:
                raise ArithmeticError("Gain arc step floor reached")
            try:
                nxt = arc.advance(current, ds)
            except (ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
                yield "retry", Step(current.gain + ds * slope, None, failure=str(exc)), None
                ds *= 0.5
            else:
                break
        if slope > 0 >= nxt.direction[-1]:
            if turned:
                raise ArithmeticError("Unexpected second maximum")
            turned = True
        current = nxt
        ds = min(max_step, ds * 1.4)
    raise ArithmeticError("Gain arc budget exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="TD-13 fields through H98 at 2963 Hz")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--step", type=float, default=1.5e-4, help="Maximum arc step in µm")
    mode.add_argument(
        "--from-h98", action="store_true", help="Independent H98 to H97 and back, without arc"
    )
    parser.add_argument("--csv", type=Path, required=True, help="New file, including retries")
    args = parser.parse_args()
    mass = np.zeros(13)
    mass[0] = 1e-3
    fields = (joint.field(args.directory, 2963.0, i) for i in range(99))
    ports = joint.Ports.from_fields(fields, 2963.0, mass)
    link = OrderLink(ports, 98, 5e6)
    with args.csv.open("x", encoding="utf-8", newline="") as stream:
        if args.from_h98:
            roundtrip(link, monotone(ports, 98), stream=stream)
            return
        source = run.explore(ports)[-1]
        initial = _record(link, "source", Step(0.0, source), True)
        writer = csv.DictWriter(stream, fieldnames=[*initial, "dgain_ds_per_um"])
        writer.writeheader()
        writer.writerow(initial)
        for stage, attempt, slope in trace(link, source, max_step=args.step):
            row = _record(link, stage, attempt, True)
            row["dgain_ds_per_um"] = slope
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
