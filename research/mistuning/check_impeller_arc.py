"""An analytic turning point and a stiffness section missed by coarse tracking.

Run python -m research.mistuning.check_impeller_arc --output <new directory>.
Only a synthetic H1 port is needed. No rotor inputs or pre-computed roots.
"""

import argparse
import csv
from math import acos, pi, sin
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from nhp.harmonic.receptance import _pairs
from research.mistuning.impeller_arc import SectionJump, StiffnessArc
from research.mistuning.impeller_joint import Ports
from research.mistuning.impeller_stiffness import path


def stiffness(a):
    """H1 in-phase branch for unit gap and imposed DC."""
    angle = acos(1.0 / a)
    return pi * (a - 1.07) / (a * angle - sin(angle))


def turning_point():
    def slope(a):
        angle = acos(1.0 / a)
        den = a * angle - sin(angle)
        return den - (a - 1.07) * (angle + sin(angle) / a)

    a = brentq(slope, 1.08, 1.5, xtol=1e-14)
    return a, stiffness(a)


def ports():
    return Ports(
        1.0,
        np.zeros(1),
        np.eye(2),
        1e-6 * np.array([[0.0, -1.0], [0.0, 1.07]]),
        1e-6 * np.array([np.zeros((2, 2)), np.diag([0.0, -1.0])]),
    )


def steps(ds, length=0.28):
    """Fixed projected arclength budget. Each corrected chord can be longer."""
    p = ports()
    begin, failed = path(p, 1, 0.0, [2.5, 2.8], mode="fixed", polish=True)
    if begin.solution is None or failed.solution is not None or not failed.failure:
        raise ArithmeticError("Expected rejection above the fold")
    arc = StiffnessArc(p, 1, 0.0, scale=0.25)
    point = arc.start(begin.ky, begin.solution)
    points = [point]
    for _ in range(round(length / ds)):
        point = arc.advance(point, ds)
        points.append(point)
    return arc, points


def refine_turn(arc, left, right, target, *, levels=5):
    """Find a pair hidden inside a single simple turn, or fail explicitly.

    Re-trace only the turning interval at successively halved local steps.
    This cannot exclude multiple turns or identify every event branch.
    """
    arc._check(left)
    arc._check(right)
    if type(levels) is not int or not 1 <= levels <= 10:
        raise ValueError("Require an integer refinement budget from 1 through 10")
    sign = np.sign(left.tangent[-1])
    if (
        right._parent is not left._stamp
        or sign * right.tangent[-1] >= 0
        or not 0 < target < np.inf
        or any(sign * (target - p.ky) <= 0 for p in (left, right))
    ):
        raise ValueError("Expected a consecutive turn hiding a possible pair")
    origin = left.solution[0]
    normal = left.tangent

    def projection(point):
        return normal[:-1] @ _pairs(point.solution[0] - origin) + normal[-1] * (
            arc.scale * np.log(point.ky / left.ky)
        )

    span = projection(right)
    count = 0
    for depth in range(1, levels + 1):
        n = 2**depth
        ds = span / n
        p = left
        found = []
        turns = 0
        for _ in range(n):
            q = arc.advance(p, ds)
            count += 1
            if not projection(q) > projection(p):
                raise ArithmeticError("Non-monotone local coordinate")
            if q.ky == target or q.tangent[-1] == 0.0:
                break  # Boundary coincidences need a different subdivision.
            if p.tangent[-1] * q.tangent[-1] < 0:
                turns += 1
            if turns > 1:
                raise ArithmeticError("More than one local turn")
            if (p.ky - target) * (q.ky - target) < 0:
                if p.tangent[-1] * q.tangent[-1] <= 0:
                    break
                try:
                    hit = arc.intersect(p, q, target)
                except SectionJump:
                    break
                if not (
                    projection(p) < projection(hit) < min(projection(q), span)
                    and hit.tangent[-1] * p.tangent[-1] > 0
                ):
                    break
                found.append(hit)
            p = q
        else:
            if len(found) == 2 and turns == 1 and found[0].tangent[-1] * found[1].tangent[-1] < 0:
                return found, depth, count
    raise ArithmeticError("Unresolved pair at the requested refinement budget")


def hidden_pair():
    _, k_max = turning_point()
    target = k_max - 1e-4
    arc, points = steps(0.02)
    [(left, right)] = [
        (a, b) for a, b in zip(points, points[1:]) if a.tangent[-1] * b.tangent[-1] < 0
    ]
    hits, depth, extra = refine_turn(arc, left, right, target)
    return [
        dict(
            stiffness=target,
            amplitude=p.solution[0][1, 1].real,
            branch_sign=np.sign(p.tangent[-1]),
            motion_error=p.motion_error,
            force_error=p.force_error,
            halvings=depth,
            additional_steps=extra,
        )
        for p in hits
    ]


def study():
    a_star, k_star = turning_point()
    # Both roots are in a single coarse step. There is no sign change at its ends.
    section = k_star - 1e-4
    exact = [brentq(lambda a: stiffness(a) - section, *b) for b in [(1.08, a_star), (a_star, 1.5)]]
    trajectories, comparisons = [], []
    for ds in (0.02, 0.01, 0.005, 0.0025, 0.00125):
        arc, points = steps(ds)
        for j, point in enumerate(points):
            a = point.solution[0][1, 1].real
            trajectories.append(
                dict(
                    ds=ds,
                    step=j,
                    amplitude=a,
                    stiffness=point.ky,
                    stiffness_defect=abs(point.ky - stiffness(a)),
                    motion_error=point.motion_error,
                    force_error=point.force_error,
                    dlogk_ds=point.tangent[-1] / arc.scale,
                )
            )
        brackets = [
            (p, q)
            for p, q in zip(points, points[1:])
            if (p.ky - section) * (q.ky - section) < 0
        ]
        hits = []
        rejected = 0
        jumps = 0
        for left, right in brackets:
            if left.tangent[-1] * right.tangent[-1] <= 0:
                rejected += 1
                continue
            try:
                hit = arc.intersect(left, right, section)
            except SectionJump:
                jumps += 1
                continue
            hits.append(hit.solution[0][1, 1].real)
        error = max(abs(np.sort(hits) - exact)) if len(hits) == 2 else None
        comparisons.append(
            dict(
                ds=ds,
                steps=len(points) - 1,
                peak_gap=k_star - max(p.ky for p in points),
                section=section,
                brackets=len(brackets),
                rejected_turns=rejected,
                rejected_distance=jumps,
                accepted=len(hits),
                max_amplitude_error=error,
            )
        )
    return trajectories, comparisons


def draw(trajectory, cases, out):
    import matplotlib.pyplot as plt

    a0, k0 = turning_point()
    fig, (panel, detail) = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    grid = np.linspace(1.135, 1.44, 900)
    line = np.array([stiffness(a) for a in grid])
    for axis in (panel, detail):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlabel("Normal amplitude A (µm)")
        axis.grid(alpha=0.18)
        axis.plot(grid, line, color="#133c55", lw=1.8, label="Exact H1 branch")
        axis.scatter([a0], [k0], color="#b84624", marker="*", zorder=5, s=90, label="Fold")
        for ds, color, symbol in [(0.02, "#0a8072", "o"), (0.00125, "#89579f", "+")]:
            if ds != 0.02 and axis is panel:
                continue
            rows = [r for r in trajectory if r["ds"] == ds]
            axis.plot(
                [r["amplitude"] for r in rows],
                [r["stiffness"] for r in rows],
                symbol,
                color=color,
                ms=5.5,
                label=f"ds = {ds:g} µm",
            )
        axis.legend(frameon=False, loc="lower center" if axis is panel else "lower left")
    panel.axhline(2.7, color="#b84624", ls="--", lw=1)
    panel.set(ylabel="Normal stiffness (N/µm)", title="A   Two intersections at k = 2.7")
    detail.axhline(cases[0]["section"], color="#b84624", ls="--", lw=1)
    detail.set(
        xlim=(a0 - 0.015, a0 + 0.015),
        ylim=(k0 - 0.0036, k0 + 0.0004),
        title="B   A section 0.0001 N/µm below the fold",
    )
    detail.ticklabel_format(useOffset=False, axis="y")
    fig.savefig(out, dpi=148)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    trajectory, cases = study()
    local = hidden_pair()
    for name, rows in (("trajectory", trajectory), ("sections", cases), ("local", local)):
        with (out / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    draw(trajectory, cases, out / "turn.png")
    print("Analytic fold (µm, N/µm)", turning_point())
    print("Worst stiffness defect", max(r["stiffness_defect"] for r in trajectory))
    for row in cases:
        print(row)


if __name__ == "__main__":
    main()
