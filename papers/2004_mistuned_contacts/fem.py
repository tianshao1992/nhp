"""各叶片的幅值比 / Forced response under unequal contact preloads."""

import numpy as np

from papers.mistuning import DIRECTION, compare
from papers.output import COLORS, plot, save, table

PAPER = "2004_mistuned_contacts"


def main():
    frequencies = (2700, 2800)
    responses = [row for hz in frequencies for row in compare(hz)[0]]
    table(PAPER, "mistuning", responses)
    blades = np.arange(1, 9)
    fig, (p, ratio) = plot()
    fig.suptitle("Tuned blades, unequal shroud preloads   /   EO4, H = 3")
    p.bar(blades, DIRECTION * 10, color=np.where(DIRECTION > 0, COLORS[0], COLORS[2]))
    p.set(
        xlabel="Joint from blade j to the next",
        ylabel="Preload deviation (%)",
        title="Mean preload 0.5 N",
        xticks=blades,
    )
    ratio.axhline(1, color="#444", linestyle="--", linewidth=1)
    for hz, marker in zip(frequencies, ("o", "s")):
        r = [v["ratio"] for v in responses if v["frequency_Hz"] == hz]
        ratio.plot(blades, r, marker=marker, label=f"{hz} Hz")
    ratio.set(
        xlabel="Blade",
        ylabel="Amplitude / tuned amplitude",
        title="Axial fundamental at fixed frequency",
        xticks=blades,
    )
    ratio.legend(frameon=False)
    save(PAPER, "mistuning", fig)


if __name__ == "__main__":
    main()
