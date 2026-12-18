"""2011 图 3–5 / Trace the first forced peak over (preload, µ), then minimize along p."""

import numpy as np
from scipy.optimize import brentq

from examples.shroud.model import problem
from examples.shroud.output import COLORS, plot, save, table
from examples.shroud.response import amplitude, contact, follow, peak_derivative, solve

PAPER = "2011_multiparametric_peaks"


def minimum(mu, interval, seed, *, h=3, count=24):
    """Solve dA*/dp=0 on a bracket where the signed sensitivity changes from − to +."""

    def evaluate(p):
        nonlocal seed
        hb = problem(p, mu=mu, h=h, count=count)
        seed = follow(hb, seed)
        return peak_derivative(hb, *seed, "n0")[1]

    a, b = interval
    if not evaluate(a) < 0 < evaluate(b):
        raise ArithmeticError("not a minimum bracket")
    p = brentq(evaluate, a, b, xtol=1e-7)
    slope = evaluate(p)
    height = amplitude(seed[1]) / 2
    for factor in (0.998, 1.002):
        _, other = follow(problem(p * factor, mu=mu, h=h, count=count), seed)
        if amplitude(other) / 2 <= height:
            raise ArithmeticError("minimum failed independent re-solve")
    return dict(mu=mu, p_N=p, limit_N=mu * p, Hz=seed[0], axial_um=height, dA_dp=slope)


def refinement():
    """每次截断都重新寻优 / Re-optimize instead of testing a fixed nominal preload."""
    fig, axes = plot()
    rows = []
    orders = (3, 5, 7, 9, 11, 13, 15)
    for count in (24, 48):
        points = []
        for h in orders:
            seed = 2780, solve(problem(2.27, h=h, count=count), 2780)
            result = minimum(0.3, (2.2, 2.35), seed, h=h, count=count)
            points.append(dict(modes=count, h=h, **result))
        rows.extend(points)
        for ax, key in zip(axes, ("p_N", "axial_um")):
            ax.plot(
                orders,
                [r[key] for r in points],
                "o-" if count == 24 else "x--",
                label=f"{count} modes",
            )
    for ax, title, unit in zip(
        axes,
        ("Re-optimized preload", "Minimum of the first axial peak"),
        ("Preload (N)", "Peak amplitude (µm)"),
    ):
        ax.set(title=title, xticks=orders, xlabel="Harmonic order", ylabel=unit)
        ax.legend()
    table(PAPER, "refinement", rows)
    save(PAPER, "refinement", fig)
    print("Lowest and highest truncations", rows[0], rows[-1], flush=True)


def main():
    refinement()
    fig, (left, right) = plot()
    rows, best = [], []
    for mu, color in zip((0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60), COLORS):
        seed = None
        sub = []
        for force in np.geomspace(0.24, 1.8, 22):
            # µp is a convenient continuation coordinate, not the instantaneous Coulomb radius.
            p = force / mu
            hb = problem(p, mu=mu)
            seed = follow(hb, seed)
            grad = peak_derivative(hb, *seed, "n0")[1]
            sub.append(
                dict(
                    mu=mu,
                    p_N=p,
                    limit_N=force,
                    Hz=seed[0],
                    axial_um=amplitude(seed[1]) / 2,
                    dA_dp=grad,
                    **contact(hb, seed[1]),
                )
            )
            if len(sub) > 1 and sub[-2]["dA_dp"] < 0 < grad:
                optimum = minimum(mu, (sub[-2]["p_N"], p), seed)
                best.append(optimum)
                left.scatter(optimum["p_N"], optimum["axial_um"], color=color, zorder=5)
                print(optimum, flush=True)
        rows.extend(sub)
        left.plot(
            [r["p_N"] for r in sub], [r["axial_um"] for r in sub], color=color, label=f"{mu:.2f}"
        )
    if len(best) != 7:
        raise ArithmeticError("missing or additional minima on the selected peak family")
    left.set(
        xscale="log",
        xlabel="Preload (N)",
        ylabel="Peak axial amplitude (µm)",
        title="EO4   /   Corrected forced peaks",
    )
    left.legend(title="µ", ncol=2, fontsize=8)
    right.plot([r["mu"] for r in best], [r["p_N"] for r in best], "o-", label="Computed minimum")
    mu = np.linspace(0.1, 0.6)
    right.plot(mu, best[3]["limit_N"] / mu, "--", label="Constant µp through µ = 0.30")
    right.set(
        xlabel="Friction coefficient", ylabel="Optimum preload (N)", title="Locus of local minima"
    )
    right.legend()
    table(PAPER, "grid", rows)
    table(PAPER, "optimum", best)
    save(PAPER, "optimum", fig)


if __name__ == "__main__":
    main()
