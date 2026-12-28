"""叶冠接触离散 / Coarsen only the contact surface on the same EO4 H8 disk."""

from dataclasses import replace
from importlib import import_module

import numpy as np

from nhp.forces.jenkins import Law
from papers.disk import geometry

PAPER = "2020_blade_root_joint"
distributed = import_module("papers.2019_anisotropic_response.fem")


def aggregate(terms, area, labels):
    """分组取位移均值，反力用转置回传 / Preserve virtual work and the total preload."""
    area = np.asarray(area)
    if np.shape(labels) != area.shape or not np.all(area > 0) or not np.isclose(area.sum(), 1):
        raise ValueError("Need one group per node and positive unit-sum areas")
    _, index = np.unique(labels, return_inverse=True)
    total = np.bincount(index, weights=area)
    lift = np.kron(np.eye(len(total))[index] * area[:, None] / total, np.eye(3))
    reduced = []
    for m in terms:
        # The first column is external forcing. Other columns are unit point reactions.
        field = np.column_stack([m.response[:, 0], m.response[:, 1:] @ lift])
        reduced.append(replace(m, b=lift.T @ m.b, response=field))
    return reduced, total


def groups():
    """16 nodes on a 4 × 4 patch. Midplanes give four area-weighted quadrants."""
    x, _, _, _, _, _, (_, high), _ = geometry()
    z, r = x[high, 2], np.linalg.norm(x[high, :2], axis=1)
    return np.zeros(len(z)), 2 * (r > r.mean()) + (z > z.mean()), np.arange(len(z))


def compare(hz, settings, retry=False):
    """Retry only a stalled Anderson iteration, preserving the HB equations and seed."""
    terms, area = distributed.maps(hz, max(h for _, h, _ in settings))
    for labels in groups():
        reduced, weights = aggregate(terms, area, labels)
        for preload, h, samples in settings:
            law = Law(0.22, 0.10, preload, 0.30, samples)
            failure = ""
            try:
                row, _, _ = distributed.solve(reduced[: h + 1], weights, law)
            except RuntimeError as error:
                if not retry or not str(error).startswith("No convergence"):
                    raise
                failure = str(error)
                # 只换非线性迭代，不换相位网格。Keep the failed attempt visible.
                row, _, _ = distributed.solve(reduced[: h + 1], weights, law, newton=True)
            yield dict(
                **row,
                initial_samples=samples,
                first_failure=failure,
                iteration="Newton" if failure else "Anderson",
            )


def main():
    from papers.output import COLORS, plot, save, table

    rows = []
    for hz in [2750, 2760, 2770, 2780, 2790, 2795, 2800, 2805, 2810, 2820, 2830, 2840, 2860]:
        rows.extend(compare(hz, [(3.0, 1, 64)], retry=True))
    checks = list(
        compare(
            2800,
            [
                (3.0, 1, 64),
                (3.0, 1, 128),
                (3.0, 3, 128),
                (3.0, 5, 128),
                (0.105, 3, 128),
                (4.6, 3, 128),
            ],
        )
    )
    table(PAPER, "discretization", rows)
    table(PAPER, "convergence", checks)
    fig, (ax, slip) = plot()
    for n, color in zip((1, 4, 16), COLORS):
        curve = [r for r in rows if r["points"] == n]
        for panel, key in ((ax, "axial_um"), (slip, "slip_area")):
            panel.plot(
                [r["frequency_Hz"] for r in curve],
                [r[key] for r in curve],
                ".-",
                color=color,
                label=f"{n} patch" if n == 1 else f"{n} patches",
            )
        print("Grid maximum", max(curve, key=lambda r: r["axial_um"]))
    ax.set(
        title="EO4   /   3 N   /   H = 1", xlabel="Frequency (Hz)", ylabel="Axial amplitude (µm)"
    )
    slip.set(
        title="Slip at any time during one cycle", xlabel="Frequency (Hz)", ylabel="Area fraction"
    )
    ax.legend()
    save(PAPER, "discretization", fig)


if __name__ == "__main__":
    main()
