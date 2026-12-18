"""交替分离的折叠边界 / Folds of the alternating separation orbit."""

import numpy as np
from scipy.optimize import brentq

from papers.orbits import Cycle, _det, _minimum, folds, orbit, record
from papers.output import COLORS, plot, save, table

PAPER = "2018_instability_boundary"


def _boundary():
    def cusp(a, b):
        f = brentq(lambda f: _det(f, _minimum(f)), a, b)
        return orbit(f, _minimum(f))

    bottom, top = cusp(3210, 3215), cusp(3410, 3415)
    rows = []

    def check(o, branch):
        c = Cycle(o, 512).solve()
        if max(abs(c.multipliers[2:])) >= 1 or min(abs(c.multipliers - 1)) > 1e-8:
            raise ArithmeticError("a different instability precedes this fold")
        rows.append(dict(branch=branch, dp_dd=o.dp_dd, det_I_plus_H=_det(o.f, o.d)) | record(c))

    check(bottom, "meeting")
    for f in np.arange(3213, 3414, 2):
        a, b = folds(f)
        check(a, "lower")
        check(b, "upper")
    check(top, "meeting")
    return rows


def main():
    def values(data, name):
        return np.array([row[name] for row in data])

    rows = _boundary()
    table(PAPER, "boundary", rows)
    fig, (left, right) = plot()
    fig.suptitle("EO4   /   Folds of alternating separation orbits   ·   two-mode subspace")
    for ax in (left, right):
        for branch in ("lower", "upper"):
            group = [r for r in rows if r["branch"] in (branch, "meeting")]
            ax.plot(
                values(group, "frequency_Hz"),
                values(group, "preload_N"),
                lw=2,
                label=f"{branch.title()} fold",
            )
        ax.set(xlabel="Frequency (Hz)", ylabel="Preload (N)")
    left.legend(frameon=False)
    right.set(xlim=(3210, 3250), ylim=(0.20, 0.85))
    right.scatter([3240], [0.31], s=40, color=COLORS[2], zorder=5, label="Three solutions checked")
    right.legend(frameon=False)
    save(PAPER, "boundary", fig)


if __name__ == "__main__":
    main()
