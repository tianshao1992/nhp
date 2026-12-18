"""Plot completed sweeps only / python -m research.blade_contact.figures"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).with_name("results")
COLORS = ("#0c7773", "#cf5523", "#4457a5")
INK = "#153447"


def data(name):
    return np.genfromtxt(
        RESULTS / f"contact_{name}.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", pad=12, weight="bold", color=INK, fontsize=13)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e9ed", lw=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#98aaba")
    ax.tick_params(colors=INK)


def response():
    freq, peaks, loads = map(data, ("frequency", "peaks", "preload"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.13)
    for ax, order in zip(axes[0], (1, 3)):
        subset = freq[freq["H"] == order]
        for kn, color in zip(np.unique(subset["kn"]), COLORS):
            curve = subset[subset["kn"] == kn]
            peak = peaks[(peaks["H"] == order) & (peaks["kn"] == kn)]
            if len(peak) != 1 or peak["fundamental"][0] < max(curve["fundamental"]) - 1e-7:
                raise ValueError("Peak does not cover this frequency sweep")
            x = np.r_[curve["omega"], peak["omega"]]
            y = np.r_[curve["fundamental"], peak["fundamental"]]
            idx = np.argsort(x)
            ax.plot(x[idx], y[idx], color=color, label=f"{kn / 1e6:g}", lw=2)
            ax.scatter(x[-1], y[-1], s=65, edgecolor="white", color=color, zorder=3)
        ax.set(ylim=(0, 1.85), xlim=(5429, 5467))
        style(
            ax,
            rf"Forced response   /   $H={order}$,  $N_0=70$",
            "Excitation frequency (rad/s)",
            r"Tip amplitude $A_1$",
        )
        ax.legend(title=r"$k_n\,/\,10^6$", frameon=False, loc="upper left")
    ax, op = axes[1]
    for order, color in zip((1, 3), COLORS):
        curve = loads[loads["H"] == order]
        best = curve[curve["work"].argmax()]
        ax.plot(curve["preload"], curve["work"], color=color, lw=2, label=f"H = {order}")
        ax.scatter(best["preload"], best["work"], color=color, s=65, edgecolor="white", zorder=3)
        op.step(
            curve["preload"], curve["opening"], where="mid", lw=2, color=color, label=f"H = {order}"
        )
        first = curve[curve["opening"] > 0][0]
        op.scatter(
            first["preload"], first["opening"], s=65, color=color, edgecolor="white", zorder=3
        )
        op.annotate(
            f"{first['preload']}",
            (first["preload"], first["opening"]),
            xytext=(9, 6),
            color=color,
            weight="bold",
            textcoords="offset points",
        )
    style(ax, "Friction work   /   5451 rad/s", r"Preload per pair $N_0$", "Work per cycle")
    style(
        op,
        "Pairs opening at least once   /   5451 rad/s",
        r"Preload per pair $N_0$",
        "Number of pairs",
    )
    ax.set_ylim(-0.005, 0.19)
    op.set(ylim=(-0.4, 9.2), yticks=np.arange(0, 10, 2))
    for item in (ax, op):
        item.set_xlim(18, 142)
        item.legend(frameon=False, loc="upper right")
    fig.savefig(RESULTS / "contact_response.png", dpi=165)
    plt.close(fig)


def convergence():
    rows = data("convergence")
    rows = rows[rows["samples"] == 64]
    ring = data("circle")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.11)
    for p, color, size in zip((70, 45, 30), COLORS, (10, 7, 4)):
        series = rows[rows["preload"] == p]
        for ax, col in zip(axes[:2], ("fundamental", "opening")):
            ax.plot(
                series["H"], series[col], "o-", color=color, lw=1.8, ms=size, label=rf"$N_0={p}$"
            )
            ax.set_xticks(np.unique(series["H"]))
    style(axes[0], "Amplitude at 5451 rad/s", "Harmonic order H", r"Tip amplitude $A_1$")
    style(axes[1], "Contact state at 5451 rad/s", "Harmonic order H", "Pairs opening per cycle")
    axes[0].set_ylim(0.45, 1.8)
    axes[0].legend(
        ncol=3, frameon=False, loc="lower center", fontsize=9, columnspacing=0.7, handlelength=1.3
    )
    axes[1].set_ylim(-0.5, 8.6)
    axes[1].set_yticks([0, 2, 4, 6, 8])
    ax = axes[2]
    for a, color in zip((1.2, 1.01, 1.0001), COLORS):
        for method, line in [("return", "--"), ("chord", "-")]:
            series = ring[(ring["radius"] == a) & (ring["method"] == method)]
            ax.plot(
                series["samples"],
                abs(series["relative_error"]) * 100,
                line,
                color=color,
                lw=1.7,
                label=f"a = {a}" if method == "chord" else None,
            )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([64, 256, 1024, 4096], ["64", "256", "1024", "4096"])
    style(
        ax,
        "Circular motion   /   energy test",
        "Intervals per period",
        "Absolute relative error (%)",
    )
    ax.plot([], [], "--", color=INK, label="Radial return")
    ax.plot([], [], "-", color=INK, label="Chord")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.savefig(RESULTS / "contact_convergence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    response()
    convergence()
