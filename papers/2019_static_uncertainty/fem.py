"""静力全局敏感性 / Cubic orientation, perturbed H8 neck width and unilateral preload."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import splu

from nhp.models.ndcsi4 import assemble, shroud_map
from papers.disk import geometry
from papers.material import Crystal

PAPER = "2019_static_uncertainty"
KN = 1e7  # N/m
INTERFERENCE = 4e-6  # m


def section(width):
    """One geometric sample. Keep the bore, periodic disk faces and shroud unchanged."""
    x, cells, _, _, t0, t1, crown, weights = geometry()
    x = x.copy()
    profile = np.maximum(0, 1 - abs(x[:, 1] - 0.029) / 0.004)
    x[:, 0] *= 1 + width * profile
    # Recheck all Gauss Jacobians and recompute the mass for the deformed geometry.
    mass = assemble(x, cells).M
    t = t0 + t1
    material = Crystal.assemble(x, cells, t)
    # 周期一致的离心载荷与 1 N 轴向外力 / Rotation 1000 rad/s in the reference geometry.
    radial = x.copy()
    radial[:, 2] = 0
    ports = np.zeros((2, len(x), 3))
    for side in crown:
        ports[0, side, 2] = weights / 2
        unit = radial[side] / np.linalg.norm(radial[side], axis=1)[:, None]
        ports[1, side, :] = weights[:, None] * unit / 2
    probes = ports.reshape(2, -1) @ t
    load = t.T @ (mass @ radial.ravel()) * 1000**2 + probes[0]
    contact = np.kron(weights, np.eye(3)) @ shroud_map(len(x), crown, 0).real @ t
    return material, load, probes, contact[0]


def static(k, load, b, overlap=INTERFERENCE):
    """One spring. Solve both K right-hand sides and check Ku+bN=f, N=kₙ[δ+bu]₊."""
    free, influence = splu(k.tocsc()).solve(np.column_stack((load, b))).T
    reaction = KN * max(0, overlap + b @ free) / (1 + KN * (b @ influence))
    u = free - reaction * influence
    error = max(
        np.linalg.norm(k @ u + b * reaction - load), abs(reaction - KN * max(0, overlap + b @ u))
    )
    if not error < 1e-7:
        raise ArithmeticError("Unbalanced static force or normal spring")
    return u, reaction, error


def statistics(y, w):
    """Tensor grid y[width, angle]. Exact two-variable ANOVA for the weighted grid."""
    mean = w @ y @ w
    var = w @ (y - mean) ** 2 @ w
    if not var > 1e-24:
        raise ValueError("Undefined Sobol indices for a constant output")
    width = w @ (y @ w - mean) ** 2 / var
    angle = w @ (w @ y - mean) ** 2 / var
    return dict(
        mean_um=mean,
        sd_um=np.sqrt(var),
        S_width=width,
        S_angle=angle,
        interaction=1 - width - angle,
    )


def quadrature(order):
    points, w = leggauss(order)
    w = w / 2
    rows = []
    for i, width in enumerate(0.08 * points):
        material, load, probes, b = section(width)
        for j, angle in enumerate(12 + 10 * points):
            k, _ = material.evaluate(np.deg2rad(angle))
            u, reaction, error = static(k, load, b)
            axial, radial = 1e6 * (probes @ u)
            rows.append(
                dict(
                    order=order,
                    width_change=width,
                    angle_deg=angle,
                    weight=w[i] * w[j],
                    axial_um=axial,
                    radial_um=radial,
                    reaction_N=reaction,
                    residual_N=error,
                )
            )
    summary = []
    open_weight = sum(r["weight"] for r in rows if r["reaction_N"] == 0)
    for field in ("axial_um", "radial_um"):
        y = np.array([r[field] for r in rows]).reshape(order, order)
        summary.append(dict(order=order, field=field, open_weight=open_weight, **statistics(y, w)))
    return summary, rows


def main():
    from papers.output import plot, save, table

    summaries, samples = [], []
    for order in (3, 5, 9, 13):
        summary, rows = quadrature(order)
        summaries.extend(summary)
        samples.extend(rows)
        print(order, "points/axis, angle indices", [round(r["S_angle"], 6) for r in summary])

    fig, axes = plot(2, 2)
    for (left, right), field in zip(axes, ("axial_um", "radial_um")):
        label = field.split("_")[0].capitalize()
        opened = [r for r in rows if r["reaction_N"] == 0]
        dots = left.scatter(
            [r["angle_deg"] for r in rows],
            [100 * r["width_change"] for r in rows],
            c=[r[field] for r in rows],
            cmap="viridis",
            s=50,
        )
        left.scatter(
            [r["angle_deg"] for r in opened],
            [100 * r["width_change"] for r in opened],
            edgecolors="black",
            facecolors="none",
            s=52,
        )
        left.set(
            xlabel="Crystal angle (deg)",
            ylabel="Neck perturbation (%)",
            title=label + " (µm)   /   Black outlines mark opening",
        )
        fig.colorbar(dots, ax=left)
        curves = [r for r in summaries if r["field"] == field]
        for key, title in (
            ("S_angle", "Angle"),
            ("S_width", "Neck"),
            ("interaction", "Interaction"),
        ):
            right.plot([r["order"] for r in curves], [r[key] for r in curves], "o-", label=title)
        right.set(
            xlabel="Gauss points per input",
            ylabel="Variance fraction",
            yscale="log",
            ylim=(3e-5, 2.0),
            title=label + "   /   Sobol indices",
            xticks=(3, 5, 9, 13),
        )
        right.legend()
    save(PAPER, "statics", fig)
    table(PAPER, "statics", summaries)
    table(PAPER, "samples", samples)


if __name__ == "__main__":
    main()
