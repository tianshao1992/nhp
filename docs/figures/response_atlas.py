"""Draw the README from the in-phase oscillator solutions of GT2006-90147, Fig. 4."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "examples/2006_direct_resonance/results"
INK = "#172F48"
COLORS = {10: "#879DAE", 50: "#008F89", 100: "#215DAA", 200: "#7155A1", 400: "#E47337"}


def read(name):
    return np.genfromtxt(RESULTS / name, delimiter=",", names=True, dtype=None, encoding="utf8")


def draw_panel(ax, h, sweeps, peaks):
    family = peaks[(peaks["observable"] == "harmonic") & (peaks["order"] == h)]
    for drive, color in COLORS.items():
        path = sweeps[(sweeps["phase_deg"] == 0) & (sweeps["drive"] == drive)]
        (peak,) = family[family["drive"] == drive]
        w, amplitude = path["omega"], path[f"H{h}"]
        # Include the corrected peak in the monotone sweep without smoothing the corner.
        assert np.all(np.diff(w) > 0)
        x, y = peak["omega"], peak["amplitude"]
        i = w.searchsorted(x)
        ax.plot(np.insert(w, i, x), np.insert(amplitude, i, y), c=color, lw=2.3, label=str(drive))
        marker = "D" if peak["kind"] == "corner" else "o"
        ax.scatter(x, y, marker=marker, color=color, s=66, edgecolor="white", lw=1.4, zorder=5)
        if marker == "D":
            ax.annotate(
                f"Corner at {x:.4f} rad/s",
                (x, y),
                xytext=(3.77, 13.8),
                color=INK,
                fontsize=11,
                va="center",
                arrowprops=dict(arrowstyle="-", color=INK, shrinkB=9),
            )

    # Parameter order is physical. Never bridge two disconnected local peak families.
    for i, segment in enumerate(np.unique(family["segment"])):
        part = family[family["segment"] == segment]
        ax.plot(
            part["omega"],
            part["amplitude"],
            ls=(0, (3, 2)),
            color=INK,
            lw=2,
            label="Peak locus" if i == 0 else None,
        )

    if h == 2:
        for drive, align, offset in [(180, "right", -6), (181, "left", 6)]:
            (p,) = family[family["drive"] == drive]
            ax.annotate(
                rf"$a={drive}$",
                (p["omega"], p["amplitude"]),
                xytext=(offset, -3 if drive == 181 else 0),
                textcoords="offset points",
                ha=align,
                va="center",
                color=INK,
                fontsize=10,
            )

    label = "Fundamental" if h == 1 else "Second harmonic"
    ax.set_title(label, loc="left", fontsize=15, color=INK, weight="bold", pad=13)
    ax.set(xlabel=r"Frequency $\omega$ (rad/s)", ylabel=rf"Amplitude $A_{h}$", yscale="log")
    ax.set_xlim((5, 10) if h == 1 else (3.1, 4.5))
    ax.set_ylim((0.17, 280) if h == 1 else (0.00075, 22))
    ax.yaxis.set_major_locator(
        FixedLocator([0.2, 1, 5, 20, 100] if h == 1 else [0.001, 0.01, 0.1, 1, 10])
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#DFE8ED", lw=0.85)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#455A71", pad=6)


def main():
    curves, peaks = read("fig34_sweeps.csv"), read("fig4_backbone.csv")
    with plt.rc_context({"font.size": 11, "axes.labelcolor": INK, "axes.labelpad": 9}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
        for h, ax in enumerate(axes, 1):
            draw_panel(ax, h, curves, peaks)
        fig.subplots_adjust(left=0.085, right=0.968, bottom=0.17, top=0.76, wspace=0.29)
        fig.text(
            0.085, 0.925, r"Excitation $a$", color=INK, va="center", weight="bold", fontsize=12
        )
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="center right",
            bbox_to_anchor=(0.214, 0.925, 0.763, 0),
            mode="expand",
            labelcolor=INK,
            ncols=6,
            frameon=False,
            handlelength=2.4,
        )
        fig.savefig(HERE / "response_atlas.png", dpi=168)
        plt.close(fig)


if __name__ == "__main__":
    main()
