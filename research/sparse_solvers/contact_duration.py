"""沿最后一次接触时长跟踪 / A local continuation coordinate for a near-grazing pair."""

import argparse

import numpy as np
from scipy.optimize import brentq, root

from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, OMEGA, trace
from research.sparse_solvers.contact_shooting import SIZE, _audit, _Cycle, _seed, diagnose
from research.sparse_solvers.run import record

CASE = CASES[31]


def width_point(case, cycle, u, width, edges, *, dk=1e-3):
    """Solve [E-s, G, θ_exit - θ_entry - width] = 0 and obtain dkₙ/dwidth.

    edges indexes the two event phases in u. 刚度列用中心差分，其他列为解析导数。
    """
    start, modes = cycle.start, cycle.modes
    entry, exit_index = edges
    if not (0 < width < 2 * np.pi and 0 < dk < cycle.kn):
        raise ValueError("Require a positive subperiod and a valid stiffness perturbation")
    if not cycle.n <= entry < exit_index < len(u):
        raise ValueError("Entry and exit must index two ordered event times")
    scale = 100.0

    def equations(y):
        state, k = y[:-1], scale * y[-1]

        def match(kn):
            return _Cycle(case.law(kn), case.omega, start, modes).match(state)

        r, jac = match(k)
        # Only the stiffness predictor column uses differences. 所有状态及相位列均为解析。
        column = (match(k + dk)[0] - match(k - dk)[0]) * (scale / (2 * dk))
        last = np.zeros(len(y))
        last[entry], last[exit_index] = -1.0, 1.0
        defect = state[exit_index] - state[entry] - width
        return np.r_[r, defect], np.vstack((np.column_stack((jac, column)), last))

    y = root(equations, np.r_[u, cycle.kn / scale], jac=True, tol=1e-11).x
    residual, jac = equations(y)
    if not (0 < y[-1] < np.inf and np.max(abs(residual)) < 1e-11):
        raise ArithmeticError("Width correction failed")
    rhs = np.zeros_like(y)
    rhs[-1] = 1
    slope = scale * np.linalg.solve(jac, rhs)[-1]
    return _Cycle(case.law(y[-1] * scale), case.omega, start, modes), y[:-1], slope


def _fixed_width(cycle, u, width):
    entry = len(u) - (3 if cycle.modes[-3] == "elastic" else 2)
    return width_point(CASE, cycle, u, width, (entry, len(u) - 1))[:2]


def _remove_stick(cycle, u):
    """Merge the last stick and slip panels. Retain their common entry and exit."""
    states = u[: cycle.n].reshape(-1, SIZE)
    phases = u[cycle.n :]
    seed = np.r_[np.delete(states, -2, axis=0).ravel(), np.delete(phases, -2)]
    modes = cycle.modes[:-3] + cycle.modes[-2:]
    return _Cycle(CASE.law(cycle.kn), OMEGA, cycle.start, modes), seed


def _describe(cycle, u, samples, difference=False):
    stick = cycle.modes[-3] == "elastic"
    row = _audit(CASE, cycle, u, samples=samples, difference=difference)
    return dict(width=u[-1] - u[-3 if stick else -2], stick=u[-2] - u[-3] if stick else 0.0, **row)


def follow(out, widths, *, samples=512):
    """Shorten just the fifth contact. Yield all attempts, including rejected topologies."""
    widths = np.asarray(widths, float)
    if (
        samples < 32
        or widths.ndim != 1
        or not len(widths)
        or not (np.all((widths > 0) & np.isfinite(widths)) and np.all(np.diff(widths) < 0))
    ):
        raise ValueError("Use strictly decreasing positive widths and at least 32 samples")
    start, modes, seed = _seed(CASE.law(CASE.target), OMEGA, out.x, out.displacement)
    if modes.count("open") != 6 or modes[-3:] != ["elastic", "positive", "open"]:
        raise ValueError("Expected five contacts ending with positive slip")
    cycle = _Cycle(CASE.law(560.0), OMEGA, start, modes)
    u = root(cycle.match, seed, method="lm", jac=True, tol=1e-12).x
    initial = _describe(cycle, u, samples)
    if not initial["passed"] or widths[0] >= initial["width"]:
        raise ArithmeticError("Need a valid wider starting orbit")
    for width in widths:
        candidate, v = _fixed_width(cycle, u, width)
        row = _describe(candidate, v, samples)
        yield row, candidate, v
        if not row["passed"] and row["stick"] < 0:
            # 负的粘着时长不是解。Try immediate slip and recheck all event inequalities.
            reduced, seed = _remove_stick(cycle, u)
            candidate, v = _fixed_width(reduced, seed, width)
            row = _describe(candidate, v, samples)
            yield row, candidate, v
        if not row["passed"]:
            return
        cycle, u = candidate, v


def crossings(path, target, *, samples=512, difference=False):
    """Correct each bracket at fixed stiffness. Reject jumps outside the width interval."""
    if not 0 < target < np.inf or samples < 32:
        raise ValueError("Require positive stiffness and at least 32 samples")
    previous = None
    for row, cycle, u in path:
        if not row["passed"]:
            continue
        if previous is not None:
            last, prev, z = previous
            if (last["k"] < target <= row["k"]) or (last["k"] > target >= row["k"]):
                if prev.modes != cycle.modes:
                    raise ArithmeticError("Refine the grid at the change of contact sequence")
                guess = z + (u - z) * ((target - last["k"]) / (row["k"] - last["k"]))
                c = _Cycle(CASE.law(target), OMEGA, cycle.start, cycle.modes)
                point = root(c.match, guess, jac=True, tol=1e-12).x
                result = _describe(c, point, samples, difference)
                if not row["width"] - 1e-10 <= result["width"] <= last["width"] + 1e-10:
                    raise ArithmeticError("Fixed-k correction left the bracket")
                yield result, c, point
        previous = row, cycle, u


def grazing(out, samples):
    """Locate the zero of the interior trial normal maximum for the four-contact orbit."""

    def evaluate(k):
        row = diagnose(CASE, out.x, out.displacement, k, samples=samples)
        if row["gap_peak"] is None or (
            not row["passed"] and "stationary normal" not in row["error"]
        ):
            raise ArithmeticError("Lost the open-interval maximum")
        return row

    k = brentq(lambda kn: evaluate(kn)["gap_peak"], 562.0, 563.0, xtol=1e-10)
    return [evaluate(kn) for kn in (k - 1e-4, k, k + 1e-4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=562.6)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--difference", action="store_true")
    args = parser.parse_args()
    with record("contact-duration", vars(args)) as folder:
        _, (five, four) = trace(CASE)
        write_csv(folder / "grazing.csv", grazing(four, args.samples))
        widths = np.r_[
            np.arange(45, 18, -1) / 1000,
            np.arange(180, 129, -1) / 10000,
            np.arange(12, 0, -1) / 1000,
        ]
        path = list(follow(five, widths, samples=args.samples))
        write_csv(folder / "duration.csv", [r for r, _, _ in path])
        if not path[-1][0]["passed"]:
            raise ArithmeticError(path[-1][0]["error"])
        checks = list(
            crossings(path, args.target, samples=args.samples, difference=args.difference)
        )
        write_csv(folder / "crossings.csv", [r for r, _, _ in checks])
        print(f"{sum(r['passed'] for r, _, _ in checks)} of {len(checks)} crossings passed")


if __name__ == "__main__":
    main()
