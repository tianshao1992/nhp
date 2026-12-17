"""Frequency responses and forced-resonance loci. Replot from solved CSVs."""

from pathlib import Path

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from examples.peak_support import figure

from .separation import DRIVES

OUTPUT = Path(__file__).with_name("results")
COLORS = ("#0072B2", "#E37A32", "#068579", "#8054B3", "#B4416A", "#916626", "#568536")
INK = "#112a41"
FREQUENCY = r"Frequency $\omega$ (rad/s)"


def data(name):
    return np.genfromtxt(
        OUTPUT / f"{name}.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )


def locus(ax, w, a, label=None, *, color=INK):
    """按参数顺序连接，不按频率排序 / Preserve parameter order across folds."""
    ax.plot(
        w,
        a,
        color=color,
        lw=2.1,
        ls=(0, (4, 2.2)),
        zorder=4,
        label=label,
        path_effects=[effects.withStroke(linewidth=3.9, foreground="white")],
    )
    if len(w) < 4:
        ax.scatter(w, a, c=color, s=10, zorder=5)


def sweep_line(ax, w, a, color, label, markers):
    # 在单调的扫频支上插入已校正的峰点。原始 CSV 中的弧长顺序始终保留。
    # Add the computed maxima to the polyline only if the FRF is single valued.
    if len(w) and np.all(np.diff(w) > 0):
        for wp, ap in markers:
            if w[0] <= wp <= w[-1]:
                i = np.searchsorted(w, wp)
                w, a = np.insert(w, i, wp), np.insert(a, i, ap)
    ax.plot(w, a, color=color, label=label, lw=1.5)
    if markers:
        ax.scatter(*zip(*markers), s=38, facecolors=color, edgecolors="white", lw=1, zorder=6)


def groups(rows, key):
    for part in np.unique(rows[key]):
        yield rows[rows[key] == part]


def separating(ax, curves, peaks, order=None, *, legend=True):
    column = "max_x" if order is None else f"H{order}"
    if order is None:
        selected = peaks[peaks["observable"] == "max_x"]
    else:
        selected = peaks[(peaks["observable"] == "harmonic") & (peaks["order"] == order)]
    for drive, color in zip(DRIVES, COLORS):
        samples = curves[(curves["phase_deg"] == 0) & (curves["drive"] == drive)]
        points = selected[selected["drive"] == drive]
        sweep_line(
            ax,
            samples["omega"],
            samples[column],
            color,
            f"a = {drive}" if legend else None,
            list(zip(points["omega"], points["amplitude"])),
        )
    label = "Peak locus" if legend else None
    for branch in groups(selected, "order"):
        for part in groups(branch, "segment"):
            locus(ax, part["omega"], part["amplitude"], label)
            label = None
    # Non-smooth peaks have a left and right slope but no stationary derivative.
    sharp = selected[selected["kind"] == "corner"]
    if len(sharp):
        # Thin dense diamond annotations only. Keep every point in the line and CSV.
        marks = np.r_[True, (np.diff(sharp["drive"]) >= 10) | (sharp["drive"][1:] % 25 == 0)]
        ax.scatter(
            sharp["omega"][marks],
            sharp["amplitude"][marks],
            s=24,
            marker="D",
            facecolors="white",
            edgecolors=INK,
            zorder=7,
            label="Corner" if legend else None,
        )
    ax.set(yscale="log", xlabel=FREQUENCY)


def figure4(curves, peaks):
    fig = plt.figure(figsize=(15, 8.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.23, 1))
    main = fig.add_subplot(grid[0, :2])
    separating(main, curves, peaks)
    main.set(
        xlim=(1.65, 20),
        ylim=(0.021, 300),
        ylabel=r"$\gamma=\max_\theta x$",
        title="Maximum displacement   /   primary and two superharmonic resonances",
    )
    path = fig.add_subplot(grid[0, 2])
    for i, branch in enumerate(groups(peaks[peaks["observable"] == "max_x"], "order")):
        for j, part in enumerate(groups(branch, "segment")):
            path.plot(
                part["drive"],
                part["omega"],
                color=COLORS[i],
                lw=2,
                label=("Primary", "Second window", "Third window")[i] if j == 0 else None,
            )
    path.set(
        xlabel="Excitation amplitude a",
        ylabel=r"$\omega_*$ (rad/s)",
        ylim=(1.8, 9.1),
        title="Peak frequencies of the waveform",
    )
    for i, (lo, hi) in enumerate(((5.7, 9.3), (3.1, 4.55), (2.05, 2.99))):
        ax = fig.add_subplot(grid[1, i])
        separating(ax, curves, peaks, i + 1, legend=False)
        ax.set_ylim(((0.085, 270), (0.00065, 18), (0.00025, 4))[i])
        ax.set(xlim=(lo, hi), ylabel=rf"$A_{i + 1}$", title=f"Harmonic {i + 1}   /   Eq. (10)")
    fig.suptitle(
        r"Fig. 4    /    Periodic separation       $N=[300+320\sin\theta]_+$,     "
        r"$k_t=30$,     $\mu=0.3$",
        fontsize=15,
    )
    figure(OUTPUT, "fig4", fig)


def overview_panel(ax, number, parameter, symbol, values, xlim):
    """Show the same signed observable for every family in the overview."""
    curves = data(f"fig{number}_sweeps")
    peaks = data(f"fig{number}_backbone")
    if number in (5, 6):
        curves = curves[curves["law"] == "printed"]
        peaks = peaks[peaks["law"] == "printed"]
    for value, color in zip(values, COLORS):
        samples = curves[curves[parameter] == value]
        marker = peaks[peaks[parameter] == value]
        pieces = groups(samples, "start") if number in (5, 6) else (samples,)
        for j, part in enumerate(pieces):
            points = list(zip(marker["omega"], marker["max_x"])) if j == 0 else []
            sweep_line(
                ax,
                part["omega"],
                part["max_x"],
                color,
                f"{symbol} = {value:g}" if j == 0 else None,
                points,
            )
    segments = groups(peaks, "segment") if number in (5, 6) else (peaks,)
    for part in segments:
        valid = (
            np.where(part["method"] == "stationary", part["max_x"], np.nan)
            if number <= 2
            else part["max_x"]
        )
        locus(ax, part["omega"], valid)
    ax.set(xlim=xlim, ylim=(0, 69) if number != 7 else (0.08, 65), xlabel=FREQUENCY)
    if number == 7:
        ax.set_yscale("log")


def plot():
    curves, peaks = data("fig34_sweeps"), data("fig4_backbone")
    figure4(curves, peaks)
    fig, axes = plt.subplots(3, 2, figsize=(14.8, 12.5), layout="constrained")
    overview_panel(
        axes[0, 0], 1, "preload", r"$N_0$", [-10000, 100, 300, 1000, 2000, 4000, 10000], (4.6, 11)
    )
    overview_panel(axes[0, 1], 2, "kt", r"$k_t$", [0, 5, 10, 30, 100], (4, 16))
    separating(axes[1, 0], curves, peaks)
    axes[1, 0].set(xlim=(1.65, 12), ylim=(0.021, 260))
    overview_panel(axes[1, 1], 5, "k", "k", [0, 20, 50, 100, 400, 800], (4, 15))
    overview_panel(axes[2, 0], 6, "g", "g", [-100, -10, 0, 10, 100], (4, 16))
    overview_panel(axes[2, 1], 7, "k", "k", [0.01, 1, 3, 10, 30], (0, 155))
    titles = [
        "01   Friction  /  normal preload",
        "02   Friction  /  tangential stiffness",
        "04   Separation  /  excitation amplitude",
        "05   Gap  /  stiffness, printed law",
        "06   Gap  /  clearance, printed law",
        "07   Cubic spring  /  stiffness",
    ]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=10)
        ax.set_ylabel(r"$\max_\theta x(\theta)$")
        ax.grid(alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(
            ncols=2,
            fontsize=8,
            framealpha=0.92,
            edgecolor="none",
            loc="upper right" if ax != axes[2, 1] else "lower right",
        )
    fig.suptitle(
        "Petrov 2006    /    Forced-response curves and resonance backbones",
        fontsize=19,
        color=INK,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D([], [], color=COLORS[0], lw=1.6, label="Frequency sweep"),
            Line2D([], [], marker="o", color=COLORS[0], ls="", label="Corrected peak"),
            Line2D([], [], color=INK, ls="--", lw=2.2, label="Forced-resonance locus"),
            Line2D([], [], marker="D", color=INK, mfc="white", ls="", label="Non-smooth peak"),
        ],
        ncols=4,
        loc="outside lower center",
        frameon=False,
        fontsize=11,
    )
    fig.savefig(OUTPUT / "backbones.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()
