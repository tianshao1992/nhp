"""GT2005-68935, Eq. (53), Figs. 1–2. Run from the repository root."""

from math import pi
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from examples.peak_support import damper, figure, save, sharp_peak, sweep, waveform
from nhp import NewtonSolver
from nhp.analysis.sensitivity import SensitivitySolver

OUTPUT = Path(__file__).with_name("results")
PARAMETERS = {"mu": r"$\mu$", "n0": r"$N_0$", "kx": r"$k_t$"}


def derivatives(problem, w, q, parameter):
    """式 (31) / Dimensionless derivatives of the signed displacement maximum."""
    s = SensitivitySolver(problem)
    p = getattr(problem.fn, parameter)
    first, second = s.solve2(problem.scalar(w), q, (parameter, parameter))
    x = waveform(problem, q)
    d = float(s.sen1_cal(q, first, absolute=False)[0])
    d2 = float(s.sen2_cal(q, first, second, absolute=False)[0])
    return p * d / x, p**2 * d2 / (100 * x)


def re_solve(problem, w, q, parameter, step):
    """独立改变参数，再完整求解 / Central difference of two re-solved orbits."""
    x = waveform(problem, q)
    p = getattr(problem.fn, parameter)
    values = []
    for factor in (1 - step, 1 + step):
        case = problem.with_parameters(**{parameter: p * factor})
        solved = NewtonSolver(case, max_iter=35, max_err=1e-12).solve_w_X(w, X0=q)
        values.append(waveform(case, solved))
    left, right = values
    return (right - left) / (2 * step * x), (left - 2 * x + right) / (100 * step**2 * x)


def slip_limits():
    # Stick ceases when |X| = μ N₀ / k_t = 3.
    return np.sort(np.sqrt(np.roots([1, 0.4**2 - 2 * 70, 70**2 - (100 / 3) ** 2])))


def calculate(problem, label):
    rows = []
    path = list(sweep(problem, 0.25, 12, ds=0.021))
    for w, q, residual in path:
        row = dict(case=label, omega=w, max_x=waveform(problem, q), residual=residual)
        for name in PARAMETERS:
            row["S1_" + name], row["S2_" + name] = derivatives(problem, w, q, name)
        rows.append(row)

    j = int(np.argmax([r["max_x"] for r in rows]))
    w, x, _ = sharp_peak(problem, path[j - 1][0], path[j + 1][0], path[j][1])
    print(label, len(rows), w, x, flush=True)
    checks = []
    for test in (5, 6.5, 7.0, 7.6, 8.5, 11):
        seed = min(path, key=lambda item: abs(item[0] - test))[1]
        q = NewtonSolver(problem, max_iter=32, max_err=1e-12).solve_w_X(test, X0=seed)
        for name in PARAMETERS:
            first, second = derivatives(problem, test, q, name)
            for h in (0.005, 0.001):
                d1, d2 = re_solve(problem, test, q, name, h)
                checks.append(
                    dict(
                        case=label,
                        omega=test,
                        parameter=name,
                        relative_step=h,
                        S1=first,
                        FD1=d1,
                        S2=second,
                        FD2=d2,
                    )
                )
    return rows, checks, dict(case=label, omega=w, max_x=x)


def plot(ax, rows, title):
    w = np.array([r["omega"] for r in rows])
    ax[0].plot(w, [r["max_x"] for r in rows], label="HB, H = 10", color="#153c62")
    for name, k in [("Free", 40), ("Stuck", 70)]:
        ax[0].plot(w, 100 / np.hypot(k - w * w, 0.4 * w), "--", alpha=0.7, label=name)
    ax[0].set(title=title, ylabel=r"$\max_\theta x$")
    for i in (1, 2):
        for (p, label), ls in zip(PARAMETERS.items(), ("-", "--", "-.")):
            ax[i].plot(w, [r[f"S{i}_" + p] for r in rows], ls, label=label)
        ax[i].set(ylabel=f"Order {i} (%)")
    ax[-1].set(xlabel=r"$\omega$ (rad/s)")


def main():
    profiles, checks, peaks = [], [], []
    fig, axes = plt.subplots(3, 3, figsize=(14, 8), sharex=True, layout="constrained")
    for i, (name, variation, phase) in enumerate(
        [
            ("Fig. 1  /  constant", 0, 0),
            ("Fig. 2  /  in phase", 3200, 0),
            ("Fig. 2  /  +90 deg (test)", 3200, pi / 2),
        ]
    ):
        data, test, peak = calculate(damper(variation=variation, phase=phase), name)
        profiles.extend(data)
        checks.extend(test)
        peaks.append(peak)
        plot(axes[:, i], data, name)
    constant = damper()

    def gradient(w):
        q = NewtonSolver(constant, max_iter=35, max_err=1e-12).solve_w_X(w)
        return derivatives(constant, w, q, "mu")[0]

    cross = brentq(gradient, 7, 7.6)
    lo, hi = slip_limits()
    criteria = [
        dict(metric=m, paper=p, calculated=x, difference=x - p)
        for m, p, x in [
            ("slip start", 6, lo),
            ("slip end", 10.2, hi),
            ("mu crossover", 7.3, cross),
            ("Fig. 2 same phase", 7.5, peaks[1]["omega"]),
            ("Fig. 2 phase +90", 7.5, peaks[2]["omega"]),
        ]
    ]
    print(criteria, flush=True)
    save(OUTPUT, "profiles", profiles)
    save(OUTPUT, "resolves", checks)
    save(OUTPUT, "peaks", peaks)
    save(OUTPUT, "comparison", criteria)
    figure(OUTPUT, "figures_1_2", fig)


if __name__ == "__main__":
    main()
