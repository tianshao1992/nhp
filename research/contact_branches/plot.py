"""定频解与连续主支 / A headless figure for the 10.3 rad/s experiment."""

from matplotlib.figure import Figure


def plot_section(rows, branch, grid, values, path):
    navy, green, orange = "#153C58", "#007D73", "#BA4C20"
    fig = Figure(figsize=(10, 4.3), layout="constrained")
    a, b = fig.subplots(1, 2)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.14)
        ax.tick_params(colors=navy)

    a.set_title("A    Two periodic orbits with lift-off", loc="left", color=navy, pad=12)
    a.axhline(0, color="#8193A0", lw=1, ls="--")
    a.plot(grid, values, color=navy, lw=1.8)
    a.set(
        xlabel=r"Contact angle $\alpha$ (rad)",
        ylabel=r"Closure $s^2+c^2-1$",
        xlim=(3.32, 4.36),
        ylim=(-0.21, 0.47),
    )
    a.text(
        0.35,
        0.91,
        "1   Continuous contact\n     checked separately",
        transform=a.transAxes,
        color=green,
        va="top",
        fontsize=9,
    )

    w = rows[0]["omega"]
    b.set_title("B    Three crossings of one branch", loc="left", color=navy, pad=12)
    b.plot(branch.values, branch.harmonic_amplitude(1), color=navy, lw=1.8)
    b.axvline(w, ls="--", color="#8193A0", lw=1)
    b.set(
        xlabel=r"Excitation frequency $\omega$ (rad/s)",
        ylabel=r"Normal fundamental $A_y$",
        xlim=(10.17, 10.52),
        ylim=(3, 27),
    )
    for r in rows:
        stable = r["growth"] < 0
        color = green if stable else orange
        i = r["crossing"]
        if r["open_shooting"] > 0:
            a.scatter(r["angle"], 0, s=70, color=color, ec="white", zorder=4)
            a.annotate(
                f"{i}   {r['angle']:.4f}",
                (r["angle"], 0),
                xytext=(10, 10 if stable else -18),
                textcoords="offset points",
                color=color,
            )
        b.scatter(w, r["Ay"], s=70, color=color, ec="white", zorder=4)
        b.annotate(
            f"{i}   {'stable' if stable else 'unstable'}",
            (w, r["Ay"]),
            xytext=(12, 9),
            textcoords="offset points",
            color=color,
        )
    fig.savefig(path, dpi=170)
