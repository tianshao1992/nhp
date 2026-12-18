"""Petrov GT2017-64023 · Figs. 1–13. Equilibrium and Floquet sensitivities."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.stability_support import (
    FIGURE,
    amplitude,
    contact_spectrum,
    curve,
    describe,
    duffing_branches,
    fold_imag,
    frequencies,
    friction_model,
    modes,
    oscillator,
    plot_columns,
    projected,
    save_figure,
    solve,
)
from nhp.analysis.sensitivity import SensitivitySolver
from nhp.analysis.stability import StabilitySolver
from nhp.forces import Cubic, Gap
from nhp.tools.Results import write_csv

OUT = Path(__file__).parent / "results"


def linear():
    """线性谱和常数导数 / Closed form, analytic equivalent of all shifted harmonics."""
    w0, eta = np.sqrt(40), 0.1
    d = np.sqrt(1 - eta**2 / 4)
    rows = []
    for w in np.linspace(0.25, 30, 1200):
        beta = fold_imag(w0 * d, w)
        peak = 100 / abs(40 - w * w + 1j * w * FIGURE)
        rows.append(
            dict(
                omega=w,
                peak=peak,
                alpha=-FIGURE / 2,
                beta1=beta,
                beta2=-beta,
                w0_alpha=-eta / 2,
                w0_beta=d,
                eta_alpha=-w0 / 2,
                eta_beta=-w0 * eta / (4 * d),
            )
        )
    return rows


def change(p, w, q, name):
    """切线沿着平衡支的变化 / Differentiate the periodic tangent along the branch."""
    dq = SensitivitySolver(p).solve1(w, q, name)
    return p.aft.get_directional_jacobian(dq, name, 1)[0, :, : p.size].numpy()


def modal_change(p, w, q, dk, dc):
    """K=ω₀², C=ηω₀. Include the orbit correction before reducing the pencil."""
    j = p.equilibrium(q, p.scalar(w), True)[1][0].numpy()
    identity = np.eye(p.size)
    dt = (p.linear.get_B(w)[0].numpy() - FIGURE * identity) / 2
    da = dk * identity + dc * dt
    dq = np.linalg.solve(j, -da @ q.numpy().ravel())
    return da + p.aft.get_directional_jacobian(p.coefficients(dq))[0].numpy()


def sensitivity(p, w, x, name):
    q = p.coefficients(x)
    stability = StabilitySolver(p)
    z, index = modes(stability.solve(w, q)[0], w)
    dl = stability.solve_sensitive(w, getattr(p.fn, name), q, name)[index]
    return z, dl[:, 0] + 1j * dl[:, 1]


def duffing():
    p = oscillator(Cubic((0,), 10))
    result = curve(p, 30, 5, 0.013)
    rows = []
    for w, x in zip(result.values, result.coefficients):
        q = p.coefficients(x)
        z, dk = sensitivity(p, w, q, "k")
        item = dict(omega=w, peak=amplitude(q), **describe(z), **describe(dk, "k_"))
        dj = change(p, w, q, "k")
        for h in (2, 5, 10):
            _, derivative = projected(p, w, q, h)
            item.update(describe(derivative(dj), f"H{h}_"))
        for name, k, c in (("w0_", 2 * np.sqrt(40), 0.1), ("eta_", 0, np.sqrt(40))):
            item.update(describe(derivative(modal_change(p, w, q, k, c), c), name))
        rows.append(item)
    return rows


def check():
    p, branches = duffing_branches()
    h = 0.001
    rows = []
    for i, q in enumerate(branches, 1):
        z, analytic = sensitivity(p, 17, q, "k")
        shifted = []
        for k in (10 - h, 10 + h):
            model = oscillator(Cubic((0,), k))
            x = solve(model, 17, q)
            shifted.append(modes(StabilitySolver(model).solve(17, x)[0], 17)[0])
        difference = (shifted[1] - shifted[0]) / (2 * h)
        rows.append(
            dict(
                branch=i,
                **describe(z),
                **describe(analytic, "analytic_"),
                **describe(difference, "fd_"),
                max_error=max(abs(analytic - difference)),
            )
        )
    return rows


def gaps():
    p = oscillator(Gap((0,), k=400, g=10, integration="event"))
    result = curve(p, 15, 4, 0.013)
    rows = []
    for w, x in zip(result.values, result.coefficients):
        z, dk = sensitivity(p, w, x, "k")
        _, dg = sensitivity(p, w, x, "g")
        rows.append(
            dict(
                omega=w,
                peak=amplitude(x),
                **describe(z),
                **describe(dk, "k_"),
                **describe(dg, "g_"),
            )
        )
    return rows


def contacts():
    p = friction_model()
    shifted = friction_model(mu=0.30001)
    rows = []
    for w, q, state, physical, _ in contact_spectrum(p, frequencies()):
        z, derivative = projected(p, w, q)
        dmu = derivative(change(p, w, q, "mu"))
        dkt = derivative(change(p, w, q, "kx"))
        new, _ = projected(shifted, w, solve(shifted, w, q))
        forward = (new - z) / 1e-5
        rows.append(
            dict(
                omega=w,
                peak=amplitude(q),
                stick=int(state is None),
                **describe(z),
                **describe(physical, "memory_"),
                **describe(dmu, "mu_"),
                **describe(forward, "fd_"),
                **describe(dkt, "kt_"),
                max_error=max(abs(forward - dmu)),
            )
        )
    return rows


def plot(name, rows, panels):
    write_csv(OUT / (name + ".csv"), rows)
    fig, axes = plt.subplots(
        len(panels) // 2, 2, figsize=(11, 2.9 * len(panels) // 2), squeeze=False
    )
    for ax, (title, fields, *limits) in zip(axes.flat, panels):
        plot_columns(ax, rows, "omega", fields.split())
        # 与原图取相同纵坐标区间，完整极值留在 CSV。Use the paper's plotting windows.
        if limits:
            ax.set_ylim(*limits[0])
        ax.set_title(title)
    save_figure(fig, OUT / (name + ".png"))


def main():
    plot(
        "fig01_02_linear",
        linear(),
        [
            ("Fig. 1   Response", "peak"),
            ("Fig. 1   Exponents", "alpha beta1 beta2"),
            ("Fig. 2   Natural frequency", "w0_alpha w0_beta"),
            ("Fig. 2   Damping factor", "eta_alpha eta_beta"),
        ],
    )
    write_csv(OUT / "omega17.csv", check())
    plot(
        "fig03_07_cubic",
        duffing(),
        [
            ("Fig. 3   Response", "peak"),
            ("Fig. 3   Exponents", "alpha1 alpha2 beta1 beta2"),
            (
                "Fig. 4   Real derivative wrt k3",
                "H2_alpha1 H5_alpha1 H10_alpha1 H2_alpha2 H5_alpha2 H10_alpha2",
                (-2, 2),
            ),
            ("Fig. 5   Imaginary derivative wrt k3", "k_beta1 k_beta2", (-1, 1)),
            ("Fig. 6   Natural frequency", "w0_alpha1 w0_alpha2", (-5, 5)),
            ("Fig. 6   Damping factor", "eta_alpha1 eta_alpha2", (-4, -2)),
            ("Fig. 7   Natural frequency", "w0_beta1 w0_beta2", (-5, 5)),
            ("Fig. 7   Damping factor", "eta_beta1 eta_beta2", (-1, 1)),
        ],
    )
    plot(
        "fig08_10_gap",
        gaps(),
        [
            ("Fig. 8   Response", "peak"),
            ("Fig. 8   Exponents", "alpha1 alpha2 beta1 beta2"),
            ("Fig. 9   Contact stiffness", "k_alpha1 k_alpha2", (-5, 5)),
            ("Fig. 10   Gap", "g_alpha1 g_alpha2", (-2, 2)),
        ],
    )
    plot(
        "fig11_13_friction",
        contacts(),
        [
            ("Fig. 11   Response", "peak"),
            ("Fig. 11   Periodic tangent", "alpha1 alpha2 beta1 beta2"),
            (
                "Fig. 12   Friction coefficient",
                "mu_alpha1 mu_alpha2 fd_alpha1 fd_alpha2 mu_beta1 mu_beta2 fd_beta1 fd_beta2",
                (-60, 60),
            ),
            ("Fig. 13   Tangential stiffness", "kt_alpha1 kt_alpha2", (-0.25, 0.25)),
        ],
    )


if __name__ == "__main__":
    main()
