"""绘图仅使用本次 HB 轨迹和原图读数 / Plot computed branches and published estimates."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .cases import GAPS, MODULATIONS, PRELOADS, RESULTS, STIFFNESS

BLUE = "#116AB0"
RED = "#BB4637"
COLORS = (BLUE, "#D16806", "#018069", "#824DA4", RED, "#717600", "#2C3F62")
STYLE = {"axes.spines.right": False, "axes.spines.top": False, "lines.linewidth": 1.6}


def linear(ax, stiffness, label, stop, style="--", color="#536476"):
    w = np.linspace(0.75, stop, 1800)
    amplitude = 100 / np.hypot(stiffness - w**2, 0.4 * w)
    ax.plot(w, amplitude, style, color=color, lw=1.1, label=label, zorder=1)


def mark(ax, readings, figure, key, color, dof="x"):
    for r in readings:
        if r["figure"] == str(figure) and r["branch"] == key and r["dof"] == dof:
            ax.plot(
                float(r["paper_omega"]),
                float(r["paper_amplitude"]),
                "o",
                color=color,
                markerfacecolor="none",
                ms=8,
                mew=1.5,
                zorder=5,
            )


def save(fig, number, title):
    fig.suptitle(f"Fig. {number}   |   {title}", fontsize=14, fontweight="bold", color="#183951")
    for ax in fig.axes:
        ax.grid(color="#DCE5EC", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(r"$\omega$  (rad/s)")
    fig.savefig(RESULTS / f"fig{number:02}.png", dpi=170, facecolor="white")
    plt.close(fig)


def legend(ax, ncol=2):
    handles, labels = ax.get_legend_handles_labels()
    marker = Line2D([], [], marker="o", linestyle="", color="#344757", mfc="none")
    ax.legend([*handles, marker], [*labels, "Paper estimate"], fontsize=8, frameon=False, ncol=ncol)


def family(ax, figure, curves, readings, series, stop):
    for color, (key, label) in zip(COLORS, series):
        c = curves[key, 0]
        ax.plot(c.omega, c.absolute, color=color, label=label)
        mark(ax, readings, figure, key, color)
    ax.set(xlim=(0, stop), ylim=(0, 43), ylabel="Max. absolute displacement")
    legend(ax, 1 if figure == 3 else 2)


@plt.rc_context(STYLE)
def plot_all(curves, readings):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    linear(ax, 40, "Separated", 20)
    linear(ax, 160, "Closed", 20, ":")
    family(ax, 2, curves, readings, [(f"g{g}_k120", f"g = {g}") for g in GAPS], 20)
    save(fig, 2, r"Gap and interference at $k_y=120$")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, layout="constrained")
    for i, (ax, (g, values)) in enumerate(zip(axes, STIFFNESS.items())):
        series = [(f"g{g}_k{k}", f"{k:g}") for k in values]
        family(ax, 3, curves, readings, series, 20)
        ax.set_title(f"({chr(97 + i)})  g = {g}")
        if i:
            ax.set_ylabel("")
    save(fig, 3, r"Normal contact stiffness $k_y$")

    for number, title, series in [
        (
            4,
            r"Static load $N_0$ at $a=200$   |   sine",
            [(f"n{n}_a200_sin", str(n)) for n in PRELOADS],
        ),
        (
            5,
            r"Modulation $a$ at $N_0=300$   |   cosine",
            [(f"n300_a{a}_cos", str(a)) for a in MODULATIONS],
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        linear(ax, 40, "Separated", 12)
        linear(ax, 70, "Stuck", 12, ":")
        family(ax, number, curves, readings, series, 12)
        save(fig, number, title)

    key = "n300_a400_cos"
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    c = curves[key, 0]
    ax.semilogy(c.omega, c.spectrum[:, 0], color="#263647", label="|DC|", lw=1.6)
    for h, y in enumerate(c.spectrum[:, 1:].T, start=1):
        ax.semilogy(c.omega, y, label=f"H{h}", lw=1.2)
    mark(ax, readings, 6, key, "#131C29")
    ax.set(xlim=(0, 12), ylim=(1e-5, 100), ylabel="Displacement amplitude")
    legend(ax, 4)
    save(fig, 6, r"Harmonics under $N= [300+400\cos\theta]_+$")

    fig, (ax, it) = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    series = [("g5_k120", "Gap"), (key, "Friction (cos)"), ("n300_a400_sin", "Friction (sin)")]
    family(ax, 7, curves, readings, series, 12)
    with (RESULTS / "iterations.csv").open(encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    for color, (key, label) in zip(COLORS, series):
        sample = [r for r in rows if r["case"] == key and r["converged"] == "True"]
        it.plot(
            [float(r["omega"]) for r in sample],
            [int(r["iterations"]) for r in sample],
            ".",
            ms=4,
            color=color,
            label=label,
        )
    failed = [float(r["omega"]) for r in rows if r["converged"] != "True"]
    it.scatter(failed, [-1] * len(failed), marker="x", c=RED, s=30, label="Failed step")
    it.set(xlim=(0, 12), ylabel="Fixed-frequency iterations", yticks=np.arange(0, 12, 2))
    it.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, 7, "Arc-length response and independent fixed-frequency Newton solves")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for i, (ax, k, color, dof) in enumerate(zip(axes, (40, 80), (BLUE, RED), "xy")):
        linear(ax, k, "No damper", 25)
        for key, label, shade in [
            ("xy_balanced", "Balanced", color),
            ("xy_printed", "No DC compensation", "#8694A1"),
        ]:
            c = curves[key, i]
            ax.semilogy(c.omega, c.absolute, label=label, color=shade)
            mark(ax, readings, 8, key, color, dof)
        ax.set(title=f"Displacement {dof}", xlim=(0, 25), ylim=(0.1, 100))
        legend(ax)
    axes[0].set_ylabel("Max. absolute displacement")
    save(fig, 8, "Two coupled degrees of freedom")
