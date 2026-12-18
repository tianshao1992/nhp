"""2011 图 3–5 / Trace the first forced peak over (preload, µ), then minimize along p."""

import numpy as np
from scipy.optimize import brentq

from examples.shroud.model import problem
from examples.shroud.output import COLORS, plot, save, table
from examples.shroud.response import amplitude, contact, follow, peak_derivative

PAPER = "2011_multiparametric_peaks"


def minimum(mu, interval, seed):
    """Solve dA*/dp=0 on a bracket where the signed sensitivity changes from − to +."""

    def evaluate(p):
        nonlocal seed
        hb = problem(p, mu=mu)
        seed = follow(hb, seed)
        return peak_derivative(hb, *seed, "n0")[1]

    a, b = interval
    if not evaluate(a) < 0 < evaluate(b):
        raise ArithmeticError("not a minimum bracket")
    p = brentq(evaluate, a, b, xtol=1e-7)
    slope = evaluate(p)
    height = amplitude(seed[1]) / 2
    for factor in (0.998, 1.002):
        _, other = follow(problem(p * factor, mu=mu), seed)
        if amplitude(other) / 2 <= height:
            raise ArithmeticError("minimum failed independent re-solve")
    return dict(mu=mu, p_N=p, limit_N=mu * p, Hz=seed[0], axial_um=height, dA_dp=slope)


def main():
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
