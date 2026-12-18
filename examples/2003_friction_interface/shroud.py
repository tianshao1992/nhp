"""2003 粘滑与分离 / Event projection for equilibrium, dense sampling for the loop."""

from math import tau

import numpy as np

from examples.shroud.model import problem
from examples.shroud.output import COLORS, plot, save, table
from examples.shroud.response import amplitude, contact, locate, solve, trace
from nhp.forces.analytic.fourier import basis

PAPER = "2003_friction_interface"


def friction_sweep():
    """保持同一法向模型 / Isolate friction, including zero traction and full stick."""
    p = 2.276475
    fig, (ax, loss) = plot()
    curves, peaks = [], []
    for mu, color in zip((0.0, 0.1, 0.3, 0.6, 5.0), COLORS):
        hb = problem(p, mu=mu)
        path = trace(hb, 2600, 2950, step=2.2)
        hz, x = locate(hb, path)
        peak = dict(mu=mu, p_N=p, Hz=hz, axial_um=amplitude(x) / 2, **contact(hb, x))
        peaks.append(peak)
        label = {0: "0  ·  frictionless", 5: "5  ·  stick limit"}.get(mu, str(mu))
        rows = [
            dict(mu=mu, p_N=p, Hz=f, axial_um=amplitude(q) / 2, **contact(hb, q)) for f, q in path
        ]
        curves.extend(rows)
        for a, key in ((ax, "axial_um"), (loss, "loss_uJ")):
            a.plot([r["Hz"] for r in rows], [r[key] for r in rows], color=color, label=label)
            a.scatter(hz, peak[key], s=45, color=color, edgecolors="white", zorder=5)
        print("Corrected axial peak", peak, flush=True)
    if peaks[0]["loss_uJ"] > 1e-8 or peaks[-1]["stick"] < 1 - 1e-8:
        raise ArithmeticError("failed frictionless or high-friction control")
    ax.set(
        title="Fixed preload 2.276475 N   /   EO4",
        xlabel="Frequency (Hz)",
        ylabel="Axial amplitude (µm)",
    )
    loss.set(
        title="Dots mark the axial peaks",
        xlabel="Frequency (Hz)",
        ylabel="Friction work per cycle (µJ)",
    )
    ax.legend(title="Friction coefficient", fontsize=8)
    table(PAPER, "friction_frf", curves)
    table(PAPER, "friction_peaks", peaks)
    save(PAPER, "friction", fig)


def main():
    friction_sweep()
    f = 2800
    fig, axes = plot(2, 2)
    rows, summary = [], []
    for i, p in enumerate((0.05, 0.105, 0.5, 4.6)):
        hb = problem(p, h=5)
        q = solve(hb, f)
        t = np.linspace(0, tau, 2049)
        x, y = (basis(t, hb.Nh) @ q.numpy().reshape(-1, 2)).T
        shear, normal = hb.fn.get_f(q.new_tensor(np.stack([x[:-1], y[:-1]])), None, None).numpy()
        shear = np.r_[shear, shear[0]]
        normal = np.r_[normal, normal[0]] + p
        state = contact(hb, q)
        work = float((0.5 * (shear[1:] + shear[:-1])) @ np.diff(x))
        if abs(work - state["loss_uJ"]) > 1e-4 or np.max(abs(shear) - 0.3 * normal) > 1e-9:
            raise ArithmeticError("Hysteresis loop failed work or friction bound check")
        summary.append(dict(Hz=f, p_N=p, axial_um=amplitude(q) / 2, work_sampled_uJ=work, **state))
        for j in range(len(t)):
            rows.append(
                dict(
                    p_N=p,
                    phase_rad=t[j],
                    tangential_um=x[j],
                    normal_um=y[j],
                    normal_N=normal[j],
                    shear_N=shear[j],
                )
            )
        ax = axes.flat[i]
        ax.plot(x, shear, color=COLORS[i], label="Shear")
        ax.plot(x, 0.3 * normal, "--", color="#808e96", lw=1, label="Coulomb limit")
        ax.plot(x, -0.3 * normal, "--", color="#808e96", lw=1)
        ax.set(
            xlabel="Axial jump (µm)",
            ylabel="Shear (N)",
            title=f"{p:g} N    /    open {state['open']:.1%}    /    slip {state['slip']:.1%}",
        )
    axes[0, 0].legend(fontsize=8)
    table(PAPER, "cycles", rows)
    table(PAPER, "contact", summary)
    save(PAPER, "cycles", fig)
    print(
        "Maximum absolute work difference (µJ)",
        max(abs(r["work_sampled_uJ"] - r["loss_uJ"]) for r in summary),
    )


if __name__ == "__main__":
    main()
