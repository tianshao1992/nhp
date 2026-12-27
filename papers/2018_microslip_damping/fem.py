"""微滑耗能 / Parallel Jenkins thresholds on the first EO4 open-shroud FE mode."""

import numpy as np

from nhp.forces.jenkins import Law
from papers.disk import modes

PAPER = "2018_microslip_damping"


def sliders(count, mu=0.30, kt=0.10, preload=2.276475):
    """等刚度，压力线性增加 / Midpoint quadrature with fixed total k and μN."""
    if count < 1 or kt <= 0 or min(mu, preload) < 0:
        raise ValueError("Need positive count and stiffness, nonnegative preload and friction")
    limits = mu * preload * (2 * np.arange(count) + 1) / count**2
    return kt / count, limits


def loss(jump, k, limits):
    """闭式一周功 / Only sliders whose elastic limit falls inside the stroke slip."""
    return 4 * limits @ np.maximum(jump - limits / k, 0)


def cycle(jump, k, limits, samples):
    """Independent time-domain return map, starting at the positive turning point."""
    x = jump * np.cos(np.linspace(0, 2 * np.pi, samples + 1))
    elastic = np.zeros((len(limits), 2, len(x)))
    elastic[:, 0] = k * x
    offset = np.zeros((len(limits), 2))
    offset[:, 0] = np.minimum(k * jump, limits) - k * jump
    radii = np.broadcast_to(limits[:, None], (len(limits), len(x)))
    shear, end, _ = Law(1, k, 1, 1).cycle(elastic, radii, offset)
    if np.max(abs(end - offset)) > 1e-10:
        raise ArithmeticError("Unclosed slider history")
    total = shear[:, 0].sum(axis=0)
    return x, total, (total[1:] + total[:-1]) @ np.diff(x) / 2


def main():
    from papers.output import COLORS, plot, save, table

    mode = modes(4)
    # Mass-normalized eigenvector, one sector. At EO4 the axial jump is 2A.
    port = abs(mode.shapes[0, 0])
    fig, axes = plot(2, 2)
    rows, loops = [], []
    cases = [(n, 0.3, 0.10) for n in (1, 4, 16, 64)]
    cases.extend([(64, 0.15, 0.10), (64, 0.3, 0.20)])
    for (n, mu, kt), color in zip(cases, COLORS):
        k, limits = sliders(n, mu, kt)
        data = []
        for a in np.geomspace(0.05, 40, 161):
            energy = 0.5e-6 * mode.values[0] * (2 * a / port) ** 2
            work = loss(2 * a, k, limits)
            eta = work / (2 * np.pi * energy)
            data.append(
                dict(
                    sliders=n,
                    mu=mu,
                    kt_N_um=kt,
                    axial_um=a,
                    energy_uJ=energy,
                    loss_uJ=work,
                    eta=eta,
                    zeta=eta / 2,
                )
            )
        rows.extend(data)
        if n == 64:
            axes[1, 1].semilogx(
                [r["axial_um"] for r in data],
                [100 * r["eta"] for r in data],
                color=color,
                label=f"μ = {mu:g}, k = {kt:g}",
            )
        if (mu, kt) != (0.3, 0.10):
            continue
        for ax, key, scale in ((axes[0, 1], "eta", 100), (axes[1, 0], "loss_uJ", 1)):
            ax.semilogx(
                [r["axial_um"] for r in data],
                [scale * r[key] for r in data],
                color=color,
                label=f"{n} slider" if n == 1 else f"{n} sliders",
            )
        # A = 2.5 µm, below macroscopic slip onset, but weak patches can already slide.
        exact = loss(5, k, limits)
        for samples in (128, 512):
            x, force, work = cycle(5, k, limits, samples)
            loops.extend(
                dict(
                    sliders=n,
                    samples=samples,
                    jump_um=u,
                    shear_N=t,
                    loss_uJ=work,
                    analytic_uJ=exact,
                )
                for u, t in zip(x, force)
            )
            print(n, samples, "Analytic / sampled work", exact, work)
        if abs(work - exact) > 5e-4:
            raise ArithmeticError("Check loop resolution")
        axes[0, 0].plot(x, force, color=color)
    axes[0, 0].set(
        title="Partial slip   /   A = 2.5 µm", xlabel="Axial jump (µm)", ylabel="Shear (N)"
    )
    axes[0, 1].legend(fontsize=8)
    axes[1, 1].legend(fontsize=8)
    for ax, title, ylabel in zip(
        axes.flat[1:],
        ("First EO4 mode", "Work per joint and cycle", "64 sliders   /   k in N/µm"),
        ("Loss factor η (%)", "Dissipation (µJ)", "Loss factor η (%)"),
    ):
        ax.set(title=title, xlabel="Blade amplitude A (µm)", ylabel=ylabel)
    table(PAPER, "damping", rows)
    table(PAPER, "cycle", loops)
    save(PAPER, "damping", fig)


if __name__ == "__main__":
    main()
