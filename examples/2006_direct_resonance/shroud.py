"""八叶叶冠受迫峰 / Parameterize the first axial forced maximum by joint preload."""

import numpy as np

from examples.shroud.model import problem
from examples.shroud.output import COLORS, plot, save, table
from examples.shroud.response import amplitude, contact, follow, locate, slope, trace

PAPER = "2006_direct_resonance"


def main():
    fig, (frf, track) = plot()
    sweeps, peaks = [], []
    levels = [-0.4, 0.5, 1.3, 2.3, 6, 20, 50]
    checked = {}
    for p, color in zip(levels, COLORS):
        hb = problem(p)
        branch = trace(hb, 2600, 2950, step=2.2)
        checked[p] = locate(hb, branch)
        for f, q in branch:
            sweeps.append(
                dict(p_N=p, Hz=f, axial_um=amplitude(q) / 2, normal_jump_um=amplitude(q, 1))
            )
        frf.plot(
            [f for f, _ in branch],
            [amplitude(q) / 2 for _, q in branch],
            color=color,
            lw=1.6,
            label=f"{p:g} N",
        )
        print(f"FRF at {p:g} N: {len(branch)} arc points", flush=True)
    seed = None
    for p in np.unique(
        np.r_[
            levels,
            -0.2,
            -0.1,
            -0.05,
            0.01,
            0.05,
            0.08,
            np.arange(1, 36) / 10,
            2.25,
            2.276475,
            np.geomspace(3.6, 40, 20),
        ]
    ):
        hb = problem(float(p))
        seed = checked[p] if p in checked else follow(hb, seed)
        f, q = seed
        peaks.append(
            dict(
                p_N=p,
                Hz=f,
                axial_um=amplitude(q) / 2,
                normal_jump_um=amplitude(q, 1),
                slope_um_Hz=slope(hb, f, q) / 2,
                **contact(hb, q),
            )
        )
    table(PAPER, "sweeps", sweeps)
    table(PAPER, "backbone", peaks)
    f, a, pressure = ([r[key] for r in peaks] for key in ("Hz", "axial_um", "p_N"))
    frf.plot(f, a, "k.--", ms=3, lw=1.1, label="Forced peaks")
    for p, color in zip(levels, COLORS):
        hz, q = checked[p]
        frf.scatter(hz, amplitude(q) / 2, color=color, edgecolors="white", zorder=5, s=50)
    frf.set(
        xlabel="Excitation frequency (Hz)",
        ylabel="Axial amplitude (µm)",
        title="EO4   /   Frequency responses and peak locus",
    )
    frf.legend(fontsize=8, ncol=2)
    track.plot(pressure, a, ".-", color=COLORS[0], ms=4)
    j = np.argmin(a)
    track.annotate(
        f"{pressure[j]:.2f} N, {a[j]:.2f} µm",
        (pressure[j], a[j]),
        xytext=(0, 34),
        textcoords="offset points",
        ha="center",
        arrowprops=dict(arrowstyle="->"),
    )
    track.set_xscale("symlog", linthresh=0.5)
    track.set_xticks(
        [-0.4, 0, 0.5, 1, 2, 5, 10, 20, 50], ["−0.4", "0", "0.5", "1", "2", "5", "10", "20", "50"]
    )
    track.set(
        xlabel="Signed preload per joint (N)",
        ylabel="Peak axial amplitude (µm)",
        title="Clearance   /   Sliding   /   Full stick",
    )
    save(PAPER, "backbone", fig)
    print("Lowest sampled peak", peaks[j])


if __name__ == "__main__":
    main()
