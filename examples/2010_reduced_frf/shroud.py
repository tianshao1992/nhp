"""2010 零频参考柔度 / Static correction, modal and harmonic truncation checks."""

from math import tau

import numpy as np

from examples.shroud.geometry import check
from examples.shroud.model import Joint, modes, problem
from examples.shroud.output import plot, save, table
from examples.shroud.response import amplitude, contact, peak, solve

PAPER = "2010_reduced_frf"


def main():
    check()
    rows, tests = [], []
    # Average joint and load ports, no inverse of a truncated rank-deficient flexibility.
    hz = np.array([2600, 2697, 2800, 2990, 3240, 3400])
    refs = np.stack([modes(4).direct(tau * f)[:2] for f in hz])
    fig, (ax, bx) = plot()
    for corrected in (False, True):
        counts = [2, 3, 4, 6, 8, 12, 24, 36, 48]
        errors = []
        for count in counts:
            joint = Joint(1, 4, count, 1, corrected)
            value = np.stack([joint.transfer(tau * f)[0][1] for f in hz])
            err = np.linalg.norm(value - refs, axis=(1, 2)) / np.linalg.norm(refs, axis=(1, 2))
            errors.append(np.max(err))
            for f, e in zip(hz, err):
                rows.append(dict(Hz=f, modes=count, reference_correction=corrected, error=e))
        ax.loglog(counts, errors, "o-", label="Static correction" if corrected else "Modal only")
    for count in [6, 24, 48]:
        for h in (1, 3, 5, 7, 9):
            hb = problem(2.276475, h=h, count=count)
            f, q = peak(hb, 2780, solve(hb, 2780))
            tests.append(dict(modes=count, h=h, Hz=f, peak_um=amplitude(q) / 2, **contact(hb, q)))
        bx.plot(
            [r["h"] for r in tests[-5:]],
            [r["peak_um"] for r in tests[-5:]],
            "o-",
            label=f"{count} modes",
        )
    ax.set(
        title="Six frequencies   /   Sparse FE reference",
        xlabel="Modes per spatial order",
        ylabel="Max. relative transfer error",
    )
    bx.set(
        title="Peak at a fixed preload of 2.276475 N",
        xlabel="Harmonic order",
        ylabel="Peak axial amplitude (µm)",
    )
    for a in (ax, bx):
        a.legend(fontsize=9)
    table(PAPER, "frf", rows)
    table(PAPER, "convergence", tests)
    save(PAPER, "convergence", fig)
    print("24 modes H3 and 48 modes H9", tests[6], tests[-1])


if __name__ == "__main__":
    main()
