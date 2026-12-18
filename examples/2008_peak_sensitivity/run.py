"""GT2008-50481. Harmonic peak sensitivity on the earlier friction oscillator."""

from pathlib import Path

import matplotlib.pyplot as plt

from examples.peak_support import damper, figure, peak_sensitivity, save
from nhp import NewtonSolver, PeakTrack
from nhp.analysis.resonance import minimum_peak, solve_peak

OUTPUT = Path(__file__).with_name("results")


def check(problem, point, name, relative_step=1e-4):
    """在扰动后的力律上重新求驻值 / Re-solve at p ± Δp."""
    p = getattr(problem.fn, name)
    h = relative_step * p

    def evaluate(value):
        case = problem.with_parameters(**{name: value})
        newton = NewtonSolver(case, max_err=1e-11, max_iter=24)
        return solve_peak(newton, name, value, point.frequency, point.coefficients)

    lo, hi = evaluate(p - h), evaluate(p + h)
    return dict(
        step=h,
        fd_w=float(hi.frequency - lo.frequency) / (2 * h),
        fd_x=(hi.amplitude - lo.amplitude) / (2 * h),
    )


def main():
    reference = damper(loss=True)
    points = PeakTrack(
        "n0", 300, 600, 6.85, arc_len=0.05, weight=0.1, weight_w=1.0, weight_p=0.01, max_steps=200
    ).solve(reference)
    optimum, interior = minimum_peak(points, NewtonSolver(reference, max_iter=24), "n0")
    if not interior:
        raise ValueError("Optimum is not bracketed")
    save(
        OUTPUT,
        "harmonic_optimum",
        [dict(n0=optimum.parameter, omega=float(optimum.frequency), H1=optimum.amplitude)],
    )
    rows, checks = [], []
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.4), layout="constrained", sharex=True)
    n0 = [point.parameter for point in points]
    ax[0, 0].plot(n0, [float(point.frequency) for point in points])
    ax[0, 1].plot(n0, [point.amplitude for point in points])
    ax[0, 1].scatter(optimum.parameter, optimum.amplitude, label=f"N = {optimum.parameter:.3f}")
    for name in ("n0", "mu", "kx"):
        data = []
        for i, point in enumerate(points):
            problem = reference.with_parameters(n0=point.parameter)
            value = getattr(problem.fn, name)
            result = peak_sensitivity(
                problem, point.frequency, point.coefficients, name, harmonic=1
            )
            row = dict(
                n0=point.parameter,
                parameter=name,
                value=value,
                omega=float(point.frequency),
                H1=point.amplitude,
                **result,
            )
            rows.append(row)
            data.append(row)
            if i % 8 == 0 or i == len(points) - 1:
                checks.append(dict(**row, **check(problem, point, name)))
        for j, (key, scale) in enumerate([("domega_dp", "omega"), ("dpeak_dp", "H1")]):
            ax[1, j].plot(
                n0,
                [r[key] * r["value"] / r[scale] for r in data],
                label=name,
                ls={"n0": "-", "mu": "--", "kx": "-."}[name],
            )
    for a, title in zip(
        ax.flat,
        [
            "Peak frequency (rad/s)",
            "First harmonic peak",
            "Normalized frequency sensitivity",
            "Normalized amplitude sensitivity",
        ],
    ):
        a.set(title=title, xlabel="Normal load")
    fig.suptitle("GT2008-50481   /   Method check on a Jenkins oscillator")
    save(OUTPUT, "sensitivities", rows)
    save(OUTPUT, "checks", checks)
    figure(OUTPUT, "peak_sensitivity", fig)
    print(len(points), optimum.parameter, optimum.amplitude, flush=True)


if __name__ == "__main__":
    main()
