"""GT2003-38475, Figs. 4–14. Prescribed paths, implicit integration."""

from pathlib import Path

import numpy as np
from numpy import cos, pi, sin

from nhp.forces import asperity_force

RESULTS = Path(__file__).with_name("results")


def histories(samples=2048):
    t = np.linspace(0, 8 * pi, 4 * samples + 1)
    x = 2 * sin(t)
    zero = np.zeros_like(t)
    cases = {}

    def record(name, x=x, y=zero, n=100, k=30, mu=0.3, **options):
        path = np.column_stack((x, y))
        f = asperity_force(t, path, n, k, mu, **options)
        limit = n * mu + zero
        if "orientation" in options:
            limit *= 1 - 0.5 * sin(np.arctan2(f[:, 1], f[:, 0]) - options["orientation"])
        cases[name] = np.column_stack((t, path, f, np.linalg.norm(f, axis=1), limit))

    for c in (10, 100, 1000):
        record(f"c{c}", c=c)
    for a in (40, 80):
        record(f"n{a}", n=100 + a * sin(t))
    for phase in (45, 90):
        record(f"phase{phase}", n=100 + 80 * sin(t + np.deg2rad(phase)))
    record(
        "multi",
        x + cos(2 * t) + 0.8 * sin(2 * t) + 0.5 * cos(3 * t) + sin(3 * t),
        n=100 + 40 * sin(t) + 32 * sin(2 * t + pi / 4),
    )
    decay = (2 + np.exp(-0.1 * t)) / 3
    record("mu", mu=0.3 * decay)
    record("kt", k=30 * decay)
    record("both", mu=0.3 * decay, k=30 * decay)
    for a in (1, 0.5, 0.1):
        for delta in (0, 60):
            record(f"ellipse{a}_{delta}", x, a * cos(t), 100 + delta * sin(t), k=100)
    for b in (1, 10):
        path = (b * (sin(t) + 0.6 * cos(t)), 0.5 * b * cos(t))
        record(f"tilt{b}", *path, n=100 + 40 * cos(t), k=100)
    record("isotropic", *path)
    for phase in (0, 90):
        record(f"axis{phase}", *path, orientation=np.deg2rad(phase))
    return cases


def curvature(samples=2048):
    """Fig. 13. Warm up for one cycle. Use the last complete period."""
    t = np.linspace(0, 4 * pi, 2 * samples + 1)
    rows = []
    for a in np.r_[1e-7, np.linspace(0.025, 2, 80)]:
        path = np.column_stack((2 * sin(t), a * cos(t)))
        f = asperity_force(t, path, 100, 100, 0.3)
        drop = 1 - np.min(np.linalg.norm(f[-samples - 1 :], axis=1)) / 30
        rows.append((a, a * a / 2, drop))
    return np.array(rows)


def plot(cases, curve):
    import matplotlib.pyplot as plt

    def canvas(rows=1, cols=2):
        return plt.subplots(rows, cols, figsize=(5.6 * cols, 3.25 * rows), layout="constrained")

    def save(fig, number):
        for ax in fig.axes:
            ax.grid(alpha=0.2)
            if ax.get_legend_handles_labels()[1]:
                ax.legend(fontsize=8, frameon=False)
        fig.savefig(RESULTS / f"fig{number:02}.png", dpi=145)
        plt.close(fig)

    def series(ax, name, label=None, *, norm=False, limit=True):
        t, _, _, fx, _, magnitude, bound = cases[name].T
        if limit:
            ax.plot(t, bound, "k--", lw=0.8)
            if not norm:
                ax.plot(t, -bound, "k--", lw=0.8)
        ax.plot(t, magnitude if norm else fx, label=label, lw=1.3)
        ax.set(xlabel="Time", ylabel="|F|" if norm else "Fx")

    def loop(ax, name, label=None, steady=True):
        data = cases[name]
        if steady:
            data = data[-(len(data) // 4 + 1) :]
        ax.plot(data[:, 1], data[:, 3], label=label)
        ax.set(xlabel="x", ylabel="Fx")

    def arrows(ax, name, label, scale):
        data = cases[name]
        cycle = data[-(len(data) // 4 + 1) :]
        (line,) = ax.plot(cycle[:, 1], cycle[:, 2], lw=1, label=label)
        _, x, y, fx, fy, _, _ = cycle[: -1 : max(1, len(cycle) // 30)].T
        ax.quiver(
            x,
            y,
            fx,
            fy,
            color=line.get_color(),
            angles="xy",
            scale_units="xy",
            scale=scale,
            width=0.004,
        )
        ax.set(xlabel="x", ylabel="y")
        ax.margins(0.32)

    fig, (a, b) = canvas()
    z = np.linspace(-2, 2, 2001)
    for c in (10, 100, 1000):
        a.plot(z, 2 * np.arctan(c * z) / pi, label=f"c={c}")
        loop(b, f"c{c}", f"c={c}")
    a.set(xlabel="Slip velocity", ylabel="Regularized sign")
    save(fig, 4)
    fig, axs = canvas(3)
    for (a, b), key, delta in zip(axs, ("c1000", "n40", "n80"), (0, 40, 80)):
        series(a, key, f"Normal amplitude {delta}")
        loop(b, key)
    save(fig, 5)
    fig, a = canvas(1, 1)
    for name, phase in zip(("n80", "phase45", "phase90"), (0, 45, 90)):
        loop(a, name, f"{phase}°")
    save(fig, 6)
    fig, (a, b) = canvas()
    series(a, "multi")
    loop(b, "multi")
    save(fig, 7)
    fig, axs = canvas(1, 3)
    for ax, key in zip(axs, ("mu", "kt", "both")):
        loop(ax, key, key, steady=False)
    save(fig, 8)
    fig, axs = canvas(1, 3)
    for ax, h in zip(axs, (1, 0.5, 0.1)):
        ax.set_title(f"a = {h}")
        for delta in (0, 60):
            arrows(ax, f"ellipse{h}_{delta}", f"N amplitude {delta}", 75)
    save(fig, 9)
    fig, axs = canvas()
    for ax, delta in zip(axs, (0, 60)):
        for h in (1, 0.5, 0.1):
            series(ax, f"ellipse{h}_{delta}", f"a={h}", norm=True, limit=h == 1)
    save(fig, 10)
    fig, axs = canvas()
    for ax, b in zip(axs, (10, 1)):
        arrows(ax, f"tilt{b}", f"b={b}", 120 / b)
    save(fig, 11)
    fig, axs = canvas()
    for ax, b in zip(axs, (10, 1)):
        series(ax, f"tilt{b}", f"b={b}", norm=True)
    save(fig, 12)
    fig, ax = canvas(1, 1)
    ax.semilogy(curve[:, 1], curve[:, 2])
    ax.axvline(0.15, ls="--", color="k", label="μN/(2k) = 0.15")
    ax.set(xlabel="Minimum curvature radius", ylabel="1 − min |F| / (μN)")
    save(fig, 13)
    fig, (a, b) = canvas()
    for key in ("isotropic", "axis0", "axis90"):
        arrows(a, key, key, 11)
        series(b, key, key, norm=True, limit=False)
    save(fig, 14)


def main():
    RESULTS.mkdir(exist_ok=True)
    coarse, fine = histories(1024), histories(4096)
    lines = ["case,max_abs_difference_1024_4096,max_ratio,last_cycle_work"]
    for name, data in fine.items():
        np.savetxt(
            RESULTS / f"{name}.csv",
            data[::8],
            header="tau,x,y,fx,fy,norm,limit",
            fmt="%.10g",
            delimiter=",",
            comments="",
        )
        error = abs(data[::4, 3:5] - coarse[name][:, 3:5]).max()
        cycle = data[-4097:]
        work = np.sum((cycle[1:, 3:5] + cycle[:-1, 3:5]) * 0.5 * np.diff(cycle[:, 1:3], axis=0))
        lines.append(f"{name},{error:.9g},{max(data[:, 5] / data[:, 6]):.10g},{work:.10g}")
    (RESULTS / "checks.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    curve = curvature(4096)
    np.savetxt(
        RESULTS / "curvature.csv", curve, delimiter=",", header="a,rho_min,force_drop", comments=""
    )
    plot(fine, curve)


if __name__ == "__main__":
    main()
