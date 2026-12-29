"""Reproduce an alternative, explicitly seeded TD-13 branch at H97, p=0.

The trial stiffnesses here are selected for this one case. They are neither
automatic branch detection nor replacements for the monotone solver.
"""

import argparse
from math import log, tau
from pathlib import Path

import numpy as np

from nhp.analysis.contact_cycle import _inspect
from nhp.harmonic.receptance import _pairs
from nhp.local import SolverError
from research.mistuning import impeller_joint as joint
from research.mistuning.impeller_arc import StiffnessArc
from research.mistuning.impeller_stiffness import force_tail, path


def _correct(arc, k, guess, sign):
    """Undamped fixed-k Newton from a nearby trial. Check both original equations."""
    eq = arc._equation(k)
    x = _pairs(guess)
    for _ in range(15):
        residual = eq.residual(x)
        delta = eq.factor(x)(residual)
        delta[2:4] = 0.0
        if max(abs(delta).max(), abs(residual).max()) < 1e-9:
            raw = arc.ports._recover(eq.phasor(x), eq.phasor(eq.reaction(x)))
            try:
                result = arc.ports.polish(arc._law(k), raw)
                return arc.start(k, result, sign=sign)
            except (ArithmeticError, SolverError) as exc:
                print("rejected correction", k, exc, flush=True)
        if not abs(delta).max() <= 0.1:
            raise ArithmeticError("Local Newton jump")
        x -= delta
    raise ArithmeticError("Fixed-stiffness iterations exhausted")


def _predict(arc, point, k):
    step = log(k / point.ky) * arc.scale / point.tangent[-1]
    return point.solution[0] + step * arc._equation(k).phasor(point.tangent[:-1])


def _report(arc, label, point):
    q, r, y = point.solution
    cycle, events = _inspect(arc._law(point.ky), q, matrix_free=True)
    print(
        label,
        point.ky,
        len(events),
        point.tangent[-1] / arc.scale,
        1e6 * abs(y[1, 0]),
        cycle.normal_peak,
        cycle.loss,
        force_tail(cycle, r),
        point.motion_error,
        point.force_error,
        flush=True,
    )
    return events


def _short_slip(sequence):
    # The first closure can be outside the displayed period. Wrap the phase,
    # not the list length. Check the short return to stick as well.
    events = sorted((phase % tau, mode) for mode, phase in sequence)
    return len(events) == 19 and any(
        mode == "negative" and 1.95 < start < 2.01 and after == "elastic" and 0 < end - start < 1e-3
        for (start, mode), (end, after) in zip(events, events[1:])
    )


def _switch(arc, point):
    for k in (1.64e6, 1.71e6, 1.77e6, 1.785e6, 1.7872e6, 1.78814e6):
        point = _correct(arc, k, _predict(arc, point, k), 1)
        if len(_report(arc, "approach", point)) != 17:
            raise ArithmeticError("Different incoming event sequence")

    # The failed trial above the switch is never accepted. Use its active
    # set for a one-sided Newton prediction back below the switch.
    probe, target = 1.7908e6, 1.7872e6
    eq = arc._equation(probe)
    x = _pairs(_predict(arc, point, probe))
    for _ in range(10):
        _, events = _inspect(arc._law(probe), eq.phasor(x), matrix_free=True)
        solve = eq.factor(x)
        trial = x - solve(eq.residual(x))
        trial[2:4] = 0.0
        print("probe only", probe, len(events), abs(eq.residual(x)).max(), flush=True)
        if len(events) == 19:
            n = x.copy()
            n[::2] = 0.0
            guess = trial + log(target / probe) * (solve(n) - n)
            guess[2:4] = 0.0
            try:
                hit = _correct(arc, target, eq.phasor(guess), -1)
            except (SolverError, ArithmeticError) as exc:
                print("rejected switch", target, exc, flush=True)
            else:
                sequence = _report(arc, "candidate", hit)
                if _short_slip(sequence):
                    return hit
        x = trial
    raise ArithmeticError("Short-slip seed not recovered")


def _trace(arc, current):
    """Return only corrected fixed-k sections. Never use rejected trials as seeds."""
    targets = list(5 * np.logspace(0, 6, 49)[45:])
    ds = 3e-5
    turned = restarted = False
    for _ in range(260):
        try:
            point = arc.advance(current, ds)
        except (ArithmeticError, SolverError) as exc:
            print("rejected step", current.ky, ds, exc, flush=True)
            ds *= 0.5
            if ds < 1e-7:
                raise
            continue
        events = _report(arc, "arc", point)
        if not turned and current.tangent[-1] < 0 <= point.tangent[-1]:
            if len(events) != 23:
                raise ArithmeticError("Different return branch")
            turned = True
        if current.ky < targets[0] <= point.ky:
            if not turned:
                raise ArithmeticError("Missing the lower turn")
            k = targets.pop(0)
            hit = point if point.ky == k else arc.intersect(current, point, k)
            _report(arc, "independent", hit)
            yield hit
            if not targets:
                return
        cosine = point.tangent @ current.tangent
        current = point
        ds = min(0.00065, ds * (1.4 if cosine > 0.93 else 0.93))
        if not turned and point.ky < 1.586e6:
            ds = min(ds, 9e-6 if point.ky < 1.584e6 else 5e-5)
        if not restarted and point.ky > 2.82e6:
            # The outgoing tangent changes sharply. Restart after small fixed-k
            # corrections, without assuming a differentiable connection.
            for k in (2.88e6, 2.8908e6, 2890985.0, 2890990.0, 2891100.0):
                if current.ky < k:
                    current = _correct(arc, k, _predict(arc, current, k), 1)
                    _report(arc, "restart", current)
            ds, restarted = 8e-6, True
    raise ArithmeticError("Independent-section budget exhausted")


def explore(ports):
    """Start with the 23rd original target. No saved nonlinear states are used."""
    arc = StiffnessArc(ports, 97, 0.0, scale=0.018)
    targets = 5 * np.logspace(0, 6, 25)
    print("k_N_per_um events dlogk_ds axial_um peak_N work_uJ tail_ratio motion_um force_N")
    for trial in path(ports, 97, 0.0, targets[:23], mode="predict"):
        if trial.solution is None:
            print("rejected approach", trial.ky, trial.failure, flush=True)
        elif trial.ky == targets[22]:
            solution = ports.polish(arc._law(trial.ky), trial.solution)
            first = arc.start(trial.ky, solution)
            if len(_report(arc, "start", first)) != 17:
                raise ArithmeticError("Different initial branch")
            return list(_trace(arc, _switch(arc, first)))
    raise ArithmeticError("Original path failed before its 23rd target")


def verify_sections(directory, ports, points, solver):
    """Reassemble the prestressed sector once, then recover 98 fields per section."""
    targets = 5 * np.logspace(0, 6, 49)[45:]
    if len(points) != len(targets) or any(
        p.ky != k or len(p.solution[0]) != 98 for p, k in zip(points, targets)
    ):
        raise ValueError("Expected the four exact H97 target sections")
    part, rows = joint.structure(solver)
    arc = StiffnessArc(ports, 97, 0.0, scale=0.018)
    print("section k combined_rel balance_rel force_N input_uJ damping_uJ contact_uJ pressure_rel")
    for point in points:
        fields = (joint.field(directory, 2963.0, h, full=True) for h in range(98))
        metrics = joint.verify(part, rows, ports, arc._law(point.ky), point.solution, fields)
        print("verified", point.ky, *metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="TD-13 linear fields through H97")
    parser.add_argument("--verify", action="store_true", help="Recover all four complete FE fields")
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    args = parser.parse_args()
    fields = (joint.field(args.directory, 2963.0, h) for h in range(98))
    mass = np.zeros(13)
    mass[0] = 1e-3
    ports = joint.Ports.from_fields(fields, 2963.0, mass)
    points = explore(ports)
    if args.verify:
        verify_sections(args.directory, ports, points, args.solver)


if __name__ == "__main__":
    main()
