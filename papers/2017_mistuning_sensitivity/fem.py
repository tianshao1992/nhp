"""逐接头预载灵敏度 / Derivatives with respect to all eight joint preloads."""

import numpy as np

from papers.mistuning import compare
from papers.output import COLORS, plot, save, table

PAPER = "2017_mistuning_sensitivity"


def main():
    frequencies = (2700, 2800)
    slopes = [row for hz in frequencies for row in compare(hz)[1]]
    table(PAPER, "sensitivity", slopes)
    blades = np.arange(1, 9)
    fig, axes = plot(2, 2)
    fig.suptitle("Tuned state   /   Sensitivity to joint preload, fixed frequency")
    for col, hz in enumerate(frequencies):
        group = [r for r in slopes if r["frequency_Hz"] == hz]
        matrix = np.array([[r[f"dA_dp{j}_um_per_N"] for j in blades] for r in group])
        top, bottom = axes[:, col]
        bound = abs(matrix).max()
        top.grid(False)
        image = top.imshow(
            matrix, cmap="RdBu_r", vmin=-bound, vmax=bound, extent=(0.5, 8.5, 8.5, 0.5)
        )
        top.set(
            xlabel="Perturbed joint",
            ylabel="Observed blade",
            xticks=blades,
            yticks=blades,
            title=f"{hz} Hz",
        )
        fig.colorbar(image, ax=top, label="Amplitude derivative (µm/N)")
        bottom.bar(blades, [r["dA_ds_um_per_pp"] for r in group], label="Implicit")
        bottom.plot(
            blades,
            [r["fd_um_per_pp"] for r in group],
            "x",
            color=COLORS[1],
            markersize=8,
            markeredgewidth=2,
            label="Re-solved ±0.01 pp",
        )
        bottom.set(
            xlabel="Blade",
            ylabel="Directional derivative (µm/pp)",
            xticks=blades,
            title=f"{hz} Hz   /   Zero-mean preload pattern",
        )
        bottom.legend(frameon=False, ncol=2, loc="upper center")
        bottom.margins(y=0.26)
    save(PAPER, "sensitivity", fig)


if __name__ == "__main__":
    main()
