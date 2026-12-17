"""GT2004-53894. Method checks on a disclosed oscillator, no FE reconstruction."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.peak_support import damper, figure, oscillator, save, waveform
from nhp import NewtonSolver, ParameterSweep
from nhp.forces import Gap

OUTPUT = Path(__file__).with_name("results")


def parameter_curve(problem, name, omega, start, step, stop):
    """固定 ω 解增广弧长方程 / Compare continuation to a fixed-p correction."""
    branch = ParameterSweep(name, omega, start, start + step, stop, endpoints=True).solve(problem)
    if branch.failure:
        raise RuntimeError(branch.failure)
    previous = None
    for p, q in zip(branch.values, branch.coefficients):
        case = problem.with_parameters(**{name: p})
        newton = NewtonSolver(case, max_iter=36, max_err=1e-12)
        x = newton.solve_w_X(omega, X0=previous)
        previous = x
        y = waveform(case, case.coefficients(q))
        reference = waveform(case, x)
        exact = (
            (100 / np.hypot(40 + p - omega**2, 0.4 * omega))
            if name == "kx" and omega == 5
            else None
        )
        yield dict(
            parameter=name,
            omega=omega,
            value=p,
            max_x=y,
            newton=reference,
            difference=y - reference,
            stuck_exact=exact,
        )


def main():
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), layout="constrained")
    rows = []
    for ax, case in zip(
        axes.flat,
        [
            (damper(preload=10000), "kx", 5, 10, 1, 55),
            (damper(), "n0", 7, 150, 10, 900),
            (damper(), "mu", 7, 0.1, 0.005, 0.7),
            (damper(), "kx", 7, 10, 1, 55),
            (oscillator(Gap((0,), 0, 30, integration="event"), loss=False), "g", 5, -10, 0.25, 10),
        ],
    ):
        data = list(parameter_curve(*case))
        rows.extend(data)
        x = [r["value"] for r in data]
        ax.plot(x, [r["max_x"] for r in data], label="Continuation")
        ax.scatter(x[::5], [r["newton"] for r in data][::5], label="Fixed value", marker="x", s=28)
        if data[0]["stuck_exact"] is not None:
            ax.plot(x, [r["stuck_exact"] for r in data], ls="--", label="Exact")
        ax.set(xlabel=case[1], ylabel="Signed maximum", title=f"Frequency = {case[2]} rad/s")
        print(case[1:3], len(data), max(abs(r["difference"]) for r in data), flush=True)
    axes.flat[-1].axis("off")
    fig.suptitle("Fixed-frequency parameter continuation   /   oscillator checks, not FE data")
    save(OUTPUT, "parameters", rows)
    figure(OUTPUT, "parameters", fig)


if __name__ == "__main__":
    main()
