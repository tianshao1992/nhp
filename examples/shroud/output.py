"""Local-only figures and tables beside each paper, separate from the original figures."""

import csv
from pathlib import Path

from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#183a59", "#ca583b", "#118577", "#a57414", "#7f59a7", "#387bb2", "#8c473f")


def folder(paper):
    path = ROOT / paper / "results" / "shroud"
    path.mkdir(parents=True, exist_ok=True)
    return path


def table(paper, name, rows):
    with (folder(paper) / f"{name}.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(rows=1, cols=2, width=11.5):
    fig, axes = plt.subplots(rows, cols, figsize=(width, 4.2 * rows), layout="constrained")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_prop_cycle(color=COLORS)
    return fig, axes


def save(paper, name, fig):
    fig.savefig(folder(paper) / f"{name}.png", dpi=160, facecolor="white")
    plt.close(fig)
