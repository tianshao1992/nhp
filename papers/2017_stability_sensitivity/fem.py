"""中间支的稳定性灵敏度 / Preload derivative on the intermediate branch."""

import numpy as np

from papers.orbits import Cycle, at_preload, folds, orbit, record, sensitivity
from papers.output import plot, save, table

PAPER = "2017_stability_sensitivity"


def _sensitivity():
    first, last = folds(3240)
    rows = []
    for d in np.linspace(first.d + 0.045, last.d - 0.008, 60):
        o = orbit(3240, d)
        c = Cycle(o, 512).solve()

        def radius(p):
            shifted = at_preload(o.f, p, first.d, last.d)
            return max(abs(Cycle(shifted, 512).solve().multipliers))

        step = 5e-7
        slope = sensitivity(c)
        # Offset the truncation error near the fold with a fourth-order central check.
        near = radius(o.p + step) - radius(o.p - step)
        far = radius(o.p + 2 * step) - radius(o.p - 2 * step)
        fd = (8 * near - far) / (12 * step)
        rows.append(
            record(c)
            | dict(
                drho_dp=slope, central_difference=fd, step_N=step, absolute_error=abs(fd - slope)
            )
        )
    return rows


def main():
    def values(data, name):
        return np.array([row[name] for row in data])

    rows = _sensitivity()
    table(PAPER, "sensitivity", rows)
    fig, (left, right) = plot()
    fig.suptitle("EO4   /   Intermediate branch at 3240 Hz   ·   two-mode subspace")
    d = values(rows, "separation_rad")
    left.plot(d, values(rows, "rho"), lw=2)
    left.set(xlabel="Separation per joint (rad)", ylabel="Largest multiplier modulus")
    right.plot(d, values(rows, "drho_dp"), label="Moving event derivative", lw=2)
    right.plot(
        d[::3],
        values(rows, "central_difference")[::3],
        "o",
        mfc="none",
        label="Re-solved central difference",
    )
    right.set_yscale("symlog", linthresh=0.3)
    right.set(xlabel="Separation per joint (rad)", ylabel="Preload sensitivity of ρ (1/N)")
    right.legend(frameon=False)
    save(PAPER, "sensitivity", fig)


if __name__ == "__main__":
    main()
