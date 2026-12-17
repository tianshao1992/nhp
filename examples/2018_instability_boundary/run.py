"""Petrov GT2018-76545 · SDOF stability boundaries, Figs. 2–8."""

from math import tau
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.stability_support import (
    FIGURE,
    PRINTED,
    amplitude,
    checked_root,
    curve,
    oscillator,
    real_parts,
    save_figure,
    segment,
)
from nhp.forces import Cubic, Gap
from nhp.tools.Results import write_csv

OUT = Path(__file__).parent / "results"


def fundamental(c, k, high):
    """单谐波起点 / A one-term seed, corrected later by H9 HB."""
    if k is None:
        w = (np.sqrt(3) * c + np.sqrt(3 * c * c + 160)) / 2
        return np.sqrt(7500) / (c * w), w, 32 * (c * w) ** 3 / (9 * np.sqrt(3) * 10000)
    b = 0.75 * k
    if high:
        w = np.sqrt(20 + np.sqrt(400 + b * (100 / c) ** 2))
        a = 100 / (c * w)
    else:
        a = (50 / b) ** (1 / 3)
        w = np.sqrt(40 + 3 * b * a * a)
    scale = [a, w]

    def fold(x):
        a, w = x * scale
        d = 40 - w * w + b * a * a
        y = d * d + (c * w) ** 2
        return np.array([a * a * y - 10000, a * a * (y + 2 * b * a * a * d)]) / 10000

    seed, _ = checked_root(fold, [1.0, 1.0])
    return *(seed * scale), k


def cubic_boundary(c, k=None, high=False):
    """增广折叠和尖点方程 / R=0, Jv=0, v'v=1, additionally u'Rxx[v,v]=0 at cusp."""
    cusp = k is None
    a, w0, k0 = fundamental(c, k, high)
    p = oscillator(Cubic((0,), k0), c, 9)
    odd = np.flatnonzero(np.arange(p.size) // 2 % 2 == 1)
    n = len(odd)
    z = -100j / (40 - w0**2 + 0.75 * k0 * a * a + 1j * c * w0)
    q0 = np.zeros(n)
    q0[:2] = z.real, -z.imag

    def expand(x):
        q = np.zeros(p.size)
        q[odd] = x
        return p.coefficients(q)

    def blocks(x, w, k3):
        p.fn.k = k3
        r, j = p.equilibrium(expand(x), p.scalar(w), True)
        return r.numpy()[0, odd], j.numpy()[0][np.ix_(odd, odd)]

    left, _, right = np.linalg.svd(blocks(q0, w0, k0)[1])

    def system(y):
        x, w = a * y[:n], w0 * y[n]
        v = y[-n:]
        r, j = blocks(x, w, k0 * y[n + 1] if cusp else k0)
        equations = np.r_[r / 100, j @ v * a / 100, v @ v - 1]
        if cusp:
            u = np.linalg.svd(j)[0][:, -1]
            u *= np.sign(u @ left[:, -1])
            hessian = p.aft.get_directional_jacobian(expand(v))[0].numpy()
            second = hessian[np.ix_(odd, odd)] @ v
            equations = np.r_[equations, u @ second * a * a / 100]
        return equations

    y, error = checked_root(system, np.r_[q0 / a, np.ones(2 if cusp else 1), right[-1]])
    return dict(
        c=c,
        k3=k0 * y[n + 1] if cusp else k0,
        branch="cusp" if cusp else "high" if high else "low",
        omega=w0 * y[n],
        peak=amplitude(expand(a * y[:n])),
        defect=error,
    )


def gap_boundary(seed, g=10, k=400, sigma=0, jump_fraction=0):
    """单接触窗的精确流 / Match periodicity and a target multiplier exp(σT)."""
    jump = k * g * jump_fraction

    def cycle(x, trace=False):
        w, phase, speed, angle = x
        closed = angle / np.sqrt(40 + k)
        opened = tau / w - closed
        a, first = segment(40 + k, w, phase, closed, -40 * g - jump, [0, speed])
        b, second = segment(40, w, phase + w * closed, opened, -40 * g, a)
        enter = np.array([[1, 0], [-jump / speed, 1]])
        leave = np.array([[1, 0], [jump / a[1], 1]])
        monodromy = second @ leave @ first @ enter
        if trace:
            if min(closed, opened, speed, -a[1]) <= 0:
                raise RuntimeError("Non-transverse switch")
            x1, _ = segment(
                40 + k, w, phase, np.linspace(0, closed, 2049), -40 * g - jump, [0, speed]
            )
            x2, _ = segment(40, w, phase + w * closed, np.linspace(0, opened, 8193), -40 * g, a)
            if x1[:, 0].min() < -1.0e-7 or x2[:, 0].max() > 1.0e-7:
                raise RuntimeError("Extra contact or release")
            peak = np.max(abs(g + np.r_[x1[:, 0], x2[:, 0]]))
            alpha = np.log(max(abs(np.linalg.eigvals(monodromy)))) * w / tau
            return peak, alpha
        return np.r_[
            a[0] * np.sqrt(40 + k),
            b - [0, speed],
            np.linalg.det(monodromy - np.exp(sigma * tau / w) * np.eye(2)),
        ]

    x, error = checked_root(cycle, seed)
    peak, alpha = cycle(x, True)
    if abs(alpha - sigma) > 1e-6:
        raise RuntimeError("The prescribed exponent is not dominant")
    return x, dict(
        g=g,
        k=k,
        target=sigma,
        jump_fraction=jump_fraction,
        omega=x[0],
        peak=peak,
        alpha=alpha,
        defect=error,
    )


# H9 频响曲线折返附近的低精度初猜 / Rounded HB guesses, each corrected by exact matching.
LOW = [7, 4.15, 7.4, 0.62]
HIGH = [8.13, 2.77, 128, 2.84]


def gap_data():
    rows = []
    for branch, seed in [("low", LOW), ("high", HIGH)]:
        base, _ = gap_boundary(seed)
        for ks in [np.geomspace(400, 40, 35), np.geomspace(400, 3200, 35)[1:]]:
            x = base
            for k in ks:
                x, item = gap_boundary(x, k=k)
                rows.append(dict(branch=branch, trace="k", **item))
        for sigma in (0, -0.2, 0.2):
            start, _ = gap_boundary(base, sigma=sigma)
            for gs in [np.linspace(10, 20, 41), np.linspace(10, 2.5, 61)[1:]]:
                x = start
                for g in gs:
                    x, item = gap_boundary(x, g=g, sigma=sigma)
                    rows.append(dict(branch=branch, trace="g", **item))
    x = HIGH
    for fraction in np.linspace(0, 1, 51):
        x, item = gap_boundary(x, jump_fraction=fraction)
        rows.append(dict(branch="high", trace="jump", **item))
    return rows


def surface():
    rows = []
    for gs in [np.linspace(10, 20, 11), np.linspace(10, 5, 6)[1:]]:
        start = HIGH
        for g in gs:
            start, _ = gap_boundary(start, g=g)
            x = start
            for k in np.geomspace(400, 3200, 22):
                x, item = gap_boundary(x, g=g, k=k)
                rows.append(item)
    rows.sort(key=lambda r: (r["g"], r["k"]))
    write_csv(OUT / "surface.csv", rows)
    fig = plt.figure(figsize=(11, 4.8))
    for i, key in enumerate(["peak", "omega"], 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        grid = [np.array([r[name] for r in rows]).reshape(-1, 22) for name in ("g", "k", key)]
        ax.plot_surface(*grid, cmap="viridis", lw=0.15, edgecolor="#142c45")
        ax.set(xlabel="Gap", ylabel="Stiffness", zlabel=key, title=f"Fig. 8   {key}")
    fig.savefig(OUT / "fig08.png", dpi=160)
    plt.close(fig)


def response():
    rows = []
    for kind, loads in [
        ("cubic", (0.02, 1, 10, 100)),
        ("k", (40, 400, 800, 1600, 3200)),
        ("g", (5, 10, 20)),
    ]:
        for value in loads:
            fn = (
                Cubic((0,), value)
                if kind == "cubic"
                else Gap(
                    (0,),
                    10 if kind == "k" else value,
                    value if kind == "k" else 400,
                    integration="event",
                )
            )
            p = oscillator(fn, harmonics=9)
            result = curve(p, 40 if kind == "cubic" else 11, 4, 0.012)
            for w, q in zip(result.values, result.coefficients):
                rows.append(
                    dict(
                        trace=kind,
                        parameter=value,
                        omega=w,
                        peak=amplitude(q),
                        alpha=max(real_parts(p, w, p.coefficients(q))),
                    )
                )
            print(kind, value, len(result.values), flush=True)
    return rows


def plot(responses, cubic, gaps):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for i, (kind, field, title) in enumerate(
        [("cubic", "k3", "Cubic stiffness"), ("k", "k", "Gap stiffness"), ("g", "g", "Gap")]
    ):
        points = [r for r in responses if r["trace"] == kind]
        ax = axes[i, 0]
        for state, color in [(True, "#1850ae"), (False, "#be4031")]:
            records = [r for r in points if (r["alpha"] < 0) == state]
            ax.scatter(
                [r["omega"] for r in records],
                [r["peak"] for r in records],
                color=color,
                s=2,
                label="Stable" if state else "Unstable",
            )
        for target in [0] if kind != "g" else [-0.2, 0, 0.2]:
            for side in ["high", "low"]:
                data = (
                    cubic
                    if kind == "cubic"
                    else [r for r in gaps if r["trace"] == kind and r["target"] == target]
                )
                subset = sorted([r for r in data if r["branch"] == side], key=lambda r: r[field])
                for a, x, y in zip(axes[i], ["omega", field, field], ["peak", "peak", "omega"]):
                    a.plot(
                        [r[x] for r in subset],
                        [r[y] for r in subset],
                        color={0: "black", -0.2: "#668c58", 0.2: "#ab7194"}[target],
                        label=f"α = {target}" if side == "high" else None,
                        lw=1.2,
                    )
                    a.set(xlabel=x, ylabel=y)
        axes[i, 0].set(title=f"Fig. {2 * i + 2}   {title}", xlim=(4, 40 if i == 0 else 10))
        axes[i, 1].set_title(f"Fig. {2 * i + 3}   Boundary response")
        axes[i, 2].set_title(f"Fig. {2 * i + 3}   Boundary frequency")
    axes[0, 1].set_yscale("log")
    save_figure(fig, OUT / "fig02_07.png")


def main():
    cubic = [cubic_boundary(c) for c in (FIGURE, PRINTED)]
    for k in np.unique(np.r_[np.geomspace(0.02, 100, 41), 1.0, 10.0]):
        cubic.extend(cubic_boundary(FIGURE, k, high) for high in [False, True])
    write_csv(OUT / "cubic_boundaries.csv", cubic)
    gaps = gap_data()
    write_csv(OUT / "gap_boundaries.csv", gaps)
    surface()
    responses = response()
    write_csv(OUT / "responses.csv", responses)
    plot(responses, cubic, gaps)


if __name__ == "__main__":
    main()
