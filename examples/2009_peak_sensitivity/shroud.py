"""2009 图 11–19 / Interference and clearance on the independent eight-blade shroud."""

import numpy as np

from examples.shroud.model import problem
from examples.shroud.output import COLORS, plot, save, table
from examples.shroud.response import amplitude, contact, solve, trace

PAPER = "2009_peak_sensitivity"


def crossings(hb, path, target):
    """按弧长顺序找交点，再定频校正 / Correct each crossing at exactly the same frequency."""
    roots = []
    for (left, x), (right, y) in zip(path, path[1:]):
        if min(left, right) <= target < max(left, right):
            seed = x + (y - x) * ((target - left) / (right - left))
            q = solve(hb, target, seed)
            if all((q - r).norm() > 1e-5 for r in roots):
                roots.append(q)
    return sorted(roots, key=lambda q: amplitude(q, 1))


def main():
    fig, (ax, detail) = plot()
    rows, roots = [], []
    for p, color in zip((-0.31, 0.1, 0.31, 1), COLORS):
        hb = problem(p, h=5)
        branch = trace(hb, 2940, 3520, step=1.3)
        hz = np.array([f for f, _ in branch])
        yn = [amplitude(q, 1) for _, q in branch]
        for i, (f, q) in enumerate(branch):
            rows.append(dict(p_N=p, index=i, Hz=f, normal_jump_um=yn[i], axial_um=amplitude(q) / 2))
        extrema = np.flatnonzero(np.diff(np.sign(np.diff(hz)))) + 1
        ax.plot(hz, yn, c=color, label=f"{p:+g} N")
        print("Signed preload, sampled turns (Hz)", p, hz[extrema], flush=True)
        if p == 0.31:
            detail.plot(hz, yn, c=color)
            for j, q in enumerate(crossings(hb, branch, 3240), 1):
                y = amplitude(q, 1)
                roots.append(
                    dict(
                        p_N=p,
                        Hz=3240,
                        rank=j,
                        normal_jump_um=y,
                        axial_um=amplitude(q) / 2,
                        **contact(hb, q),
                    )
                )
                detail.scatter(3240, y, color=COLORS[1], zorder=5)
                detail.annotate(
                    f"{y:.2f} µm",
                    (3240, y),
                    xytext=(7, 7 if j != 1 else -14),
                    textcoords="offset points",
                    fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1},
                )
            if len(roots) != 3:
                raise ArithmeticError("expected three distinct, corrected crossings")
    ax.set(title="Clearance and interference", xlabel="Frequency (Hz)", ylabel="Normal jump (µm)")
    ax.legend(title="Signed preload")
    detail.axvline(3240, ls="--", lw=0.9, color="gray", zorder=0)
    detail.set(
        xlim=(3206, 3264),
        yscale="log",
        title="Three solutions at 0.31 N",
        xlabel="Frequency (Hz)",
        ylabel="Normal jump (µm)",
    )
    table(PAPER, "branches", rows)
    table(PAPER, "crossings", roots)
    save(PAPER, "branches", fig)
    print(roots)


if __name__ == "__main__":
    main()
