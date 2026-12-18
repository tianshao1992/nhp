"""Petrov GT2016-57959 · Figs. 1–12. Periodic SDOF response and perturbations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from examples.stability_support import (
    FIGURE,
    PRINTED,
    amplitude,
    contact_spectrum,
    curve,
    describe,
    duffing_branches,
    frequencies,
    friction_model,
    modes,
    oscillator,
    plot_columns,
    projected,
    save_figure,
    variational,
    wave,
)
from nhp.analysis.stability import StabilitySolver
from nhp.forces import Cubic, Gap
from nhp.tools.Results import write_csv

OUT = Path(__file__).parent / "results"


def spectrum(p, start, compare=False):
    result = curve(p, start, 4, 0.013)
    stability = StabilitySolver(p)
    rows = []
    for w, x in zip(result.values, result.coefficients):
        q = p.coefficients(x)
        z, _ = modes(stability.solve(w, q)[0], w)
        row = dict(omega=w, peak=amplitude(q), **describe(z))
        if compare:
            for h in (1, 3, 5, 10):
                row.update(describe(projected(p, w, q, h)[0], f"H{h}_"))
            row.update(describe(projected(p, w, q, 10, False)[0], "linear_"))
        rows.append(row)
    return rows


def perturbation(p, w, q, t):
    """式 (39) 时域重构 / Initial conditions determine both modal weights."""
    la, u = StabilitySolver(p).solve(w, q)
    z = la[:, 0] + 1j * la[:, 1]
    h = np.arange(p.Nh)
    a, b = u[: p.size : 2], u[1 : p.size : 2]
    x0 = np.array([-4.0e-6, 0.0])
    weights = np.linalg.solve(np.stack([a.sum(axis=0), w * h @ b + z * a.sum(axis=0)]), x0)
    angle = np.outer(w * t, h)
    series = (np.cos(angle) @ a + np.sin(angle) @ b) * np.exp(np.outer(t, z))
    model = (series @ weights).real

    def rhs(time, y):
        tangent = 40 + 30 * wave(q, w * time) ** 2
        return [y[1], -tangent * y[0] - FIGURE * y[1]]

    rv = solve_ivp(rhs, [0, t[-1]], x0, t_eval=t, method="DOP853", atol=1e-15, rtol=5e-10)
    if not rv.success:
        raise RuntimeError(rv.message)
    return model, rv.y[0]


def check_branches():
    fig, axes = plt.subplots(3, 1, figsize=(9, 7))
    checks = []
    signals = []
    for c in (PRINTED, FIGURE):
        p, solutions = duffing_branches(c)
        for branch, q in enumerate(solutions, 1):
            la, _ = modes(StabilitySolver(p).solve(17, q)[0], 17)
            rho, closure, _ = variational(p, 17, q)
            item = dict(
                c=c, branch=branch, peak=amplitude(q), **describe(la), rho_time=rho, closure=closure
            )
            if c == FIGURE:
                t = np.linspace(0, 3 if branch == 2 else 10, 1201)
                estimate, reference = perturbation(p, 17, q, t)
                err = max(abs(estimate - reference)) / max(abs(reference))
                print(f"Fig.{branch + 5} branch {branch} relative max error {err:.5g}", flush=True)
                signals.extend(
                    dict(branch=branch, time=u, hill=x, ivp=y)
                    for u, x, y in zip(t, estimate, reference)
                )
                ax = axes[branch - 1]
                ax.plot(t, estimate, label="Hill")
                ax.plot(t[::12], reference[::12], "o", ms=3, fillstyle="none", label="RK (DOP853)")
                ax.set(
                    title=f"Fig. {branch + 5}   Branch {branch}    max error / max |RK| = {err:.2g}",
                    ylabel="Perturbation",
                    xlabel="Time (s)",
                )
            checks.append(item)
    write_csv(OUT / "omega17.csv", checks)
    write_csv(OUT / "perturbations.csv", signals)
    save_figure(fig, OUT / "fig06_08.png")


def main():
    cubic = spectrum(oscillator(Cubic((0,), 10)), 30, True)
    write_csv(OUT / "cubic.csv", cubic)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    plot_columns(axes[0, 0], cubic, "omega", ["peak"])
    axes[0, 0].set(title="Fig. 1   Cubic response", ylabel="max |x|")
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0,
        0.6,
        "Cubic spring    k₃ = 10\nOrbit    H = 10\nPerturbation    H = 1, 3, 5, 10\nPrimary pair    physical Hill exponents\nLinear model    drop λ²M",
        fontsize=11,
        linespacing=1.7,
    )
    for i, key in enumerate(["alpha", "beta"], 1):
        ax = axes[0, i]
        plot_columns(
            ax, cubic, "omega", [prefix + key + s for prefix in ("", "linear_") for s in ("1", "2")]
        )
        ax.set(title=f"Fig. {1 + i}   Hill and linear approximation", ylabel=key)
        ax = axes[1, i]
        for h in (1, 3, 5, 10):
            for s in ("1", "2"):
                ax.plot(
                    [r["omega"] for r in cubic],
                    [r[f"H{h}_{key}{s}"] for r in cubic],
                    ".",
                    ms=3,
                    color=f"C{h % 10}",
                    label=f"H{h}" if s == "1" else None,
                )
        ax.set(
            title=f"Fig. {i + 3}   Perturbation orders",
            ylabel=key,
            xlabel="Angular frequency (rad/s)",
        )
    save_figure(fig, OUT / "fig01_05.png")
    check_branches()
    gap = spectrum(oscillator(Gap((0,), k=400, g=10, integration="event")), 15)
    write_csv(OUT / "gap.csv", gap)
    friction = []
    p = friction_model()
    for w, q, s, z, defect in contact_spectrum(p, frequencies()):
        a = amplitude(q)
        pair, _ = projected(p, w, q)
        friction.append(
            dict(
                omega=w,
                peak=a,
                exact_peak=a if s is None else s[0],
                stick=int(s is None),
                defect=defect,
                **describe(pair),
                **describe(z, "memory_"),
            )
        )
    write_csv(OUT / "friction.csv", friction)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for row, rows, title in zip(
        axes, [gap, friction], ["Figs. 9–10   Gap", "Figs. 11–12   Friction"]
    ):
        for ax, key in zip(row, ["peak", "alpha", "beta"]):
            columns = [key] if key == "peak" else [key + "1", key + "2"]
            if rows is friction and key != "peak":
                columns += ["memory_" + key + "1", "memory_" + key + "2"]
            plot_columns(ax, rows, "omega", columns)
            ax.set(title=title, ylabel=key)
    save_figure(fig, OUT / "fig09_12.png")


if __name__ == "__main__":
    main()
