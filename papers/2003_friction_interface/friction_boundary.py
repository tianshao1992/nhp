"""四段接触的折点和失稳 / Join two high-stiffness orbits through a local amplitude cut."""

import argparse
from math import exp, log, pi

import numpy as np
from scipy.optimize import brentq, root

from .friction_replay import Replay, save, seeds
from .friction_shooting import Events, accuracy, closure_distance


def at_amplitude(x, phase, kn, target, *, refine=False):
    """Solve P(X,k)−X=0 and |q₁|−A=0. k stays positive in log coordinates."""
    if not (0 < target < np.inf and 0 < kn < np.inf):
        raise ValueError("Positive amplitude and stiffness required")
    model = Replay(kn)
    controls, eps = accuracy(refine)

    def residual(z):
        model.kn = exp(z[6])
        y, arcs = Events(model, **controls).cycle(z[:6], phase)
        if len(arcs) != 4:
            raise ArithmeticError("Expected four closures")
        return np.r_[y[:6] - z[:6], np.hypot(*y[8:10]) / pi - target]

    ans = root(residual, np.r_[x, log(kn)], options=dict(xtol=1e-10, eps=1e-14))
    if not np.max(abs(residual(ans.x))) <= 1e-9:
        raise ArithmeticError("Unresolved amplitude cut")
    state = ans.x[:6]
    row = Events(model, **controls).measure(state, phase, eps)
    return state, dict(kn=model.kn, **row, move_um=max(abs(state - x)), nfev=ans.nfev)


def crossing(points, solve, kind):
    """Use a signed determinant to bracket a real multiplier, then check its distance."""
    key, distance = ("fold_det", "near_plus") if kind == "fold" else ("flip_det", "near_minus")
    exact = [(x, p) for x, p in points if p[key] == 0]
    brackets = [(a, b) for a, b in zip(points, points[1:]) if a[1][key] * b[1][key] < 0]
    if (
        len(exact) == 1
        and not brackets
        and exact[0][1][distance] <= 1e-5
        and abs(exact[0][1]["radius"] - 1) <= 1e-5
    ):
        return exact[0]
    if len(brackets) != 1 or exact:
        raise ArithmeticError(f"Expected one resolved {kind} bracket")
    (x, left), (_, right) = brackets[0]
    parameter = "normal_um" if kind == "fold" else "kn"
    a, b = left[parameter], right[parameter]
    saved = {}

    def value(t):
        if t not in saved:
            saved[t] = solve(x, left["kn"], a + t * (b - a))
        return saved[t][1][key]

    t = brentq(value, 0.0, 1.0, xtol=1e-6)
    state, row = saved[t]
    if row[distance] > 1e-5 or abs(row["radius"] - 1) > 1e-5:
        raise ArithmeticError("Unresolved critical multiplier")
    return state, row


def study(*, refine=False):
    """Follow both arms down to 1292 N/μm, then change parameter near the turn."""
    controls, eps = accuracy(refine)
    count = 2 if refine else 1
    cuts = np.geomspace(1e4, 1292, 16 * count + 1)
    ends = []
    for h in (1, 5):
        [(trial, guess, phase, _, _)] = seeds(h, [1e4])
        x, row = Events(trial, **controls).solve(guess, phase, eps)
        if row["arcs"] != 4:
            raise ArithmeticError("The initial correction changed branch")
        points = [(x, dict(kn=1e4, **row))]

        def fixed(seed, _, k):
            state, info = Events(Replay(k), **controls).solve(seed, phase, eps)
            if info["arcs"] != 4 or info["move_um"] > 0.08:
                raise ArithmeticError("Refine stiffness before tracing this branch")
            return state, dict(kn=k, **info)

        for k in cuts[1:]:
            points.append(fixed(points[-1][0], None, k))
        for _, point in points:
            yield dict(H=h, phase=phase, kind="arm", **point)
        if h == 1:
            _, flip = crossing(points, fixed, "flip")
            yield dict(H=h, phase=phase, kind="flip", **flip)
        ends.append((phase, *points[-1]))

    # The two paths start on different sections. Keep arm 1's cut through the turn.
    (phase, x, a), (other_phase, other, b) = ends

    def amplitude(seed, k, target):
        return at_amplitude(seed, phase, k, target, refine=refine)

    arc = [(x, a)]
    for target in np.linspace(a["normal_um"], b["normal_um"], 12 * count + 1)[1:]:
        x, row = amplitude(x, arc[-1][1]["kn"], target)
        if row["move_um"] > 0.01:
            raise ArithmeticError("Refine the amplitude increment")
        arc.append((x, row))
        yield dict(H=1, phase=phase, kind="bridge", **row)

    def signature(state, k, angle):
        events = []
        Events(Replay(k), **controls).cycle(state, angle, closures=events)
        return np.asarray(events)

    change = closure_distance(
        signature(x, row["kn"], phase), signature(other, b["kn"], other_phase)
    )
    if abs(row["kn"] - b["kn"]) > 1e-4 or change > 1e-7:
        raise ArithmeticError("The opposite arm was not recovered")
    _, fold = crossing(arc, amplitude, "fold")
    if not fold["kn"] < min(point["kn"] for _, point in arc):
        raise ArithmeticError("No resolved local stiffness minimum")
    yield dict(H=1, phase=phase, kind="fold", join_error=change, **fold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    rows = []
    for row in study(**vars(args)):
        print(row["kind"], row["kn"], row["normal_um"], row["radius"], flush=True)
        rows.append(row)
    save("friction_boundary" + ("_fine" if args.refine else ""), rows)


if __name__ == "__main__":
    main()
