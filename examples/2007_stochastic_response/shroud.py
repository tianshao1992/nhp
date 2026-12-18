"""GT2007-27981 式 (3)–(4) 的独立扩展 / Tuned eight-blade NDCSI4 H8 model.

每次抽样全盘共用同一预压与摩擦系数，不引入逐片失谐。Independent positive
lognormal inputs have prescribed means and coefficients of variation (CV).
"""

from math import tau

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from examples.shroud.model import problem
from examples.shroud.response import amplitude, contact, slope, solve

PAPER = "2007_stochastic_response"
HZ = 2725.0
MU = 0.30
CV = np.array([0.10, 0.05])
ORDERS = (5, 9, 15)


def quadrature(mean, order):
    """X = E[X] exp(sZ − s²/2), s² = log(1 + CV²). Z ~ N(0, I)."""
    x, w = hermegauss(order)
    z = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    s = np.sqrt(np.log1p(CV**2))
    return mean * np.exp(s * z - s**2 / 2), np.outer(w, w).ravel() / tau


def nominal(p):
    """单叶基波 A = |d_z,1|/2 / Check both derivatives by central differences."""
    hb = problem(p, mu=MU)
    q = solve(hb, HZ)
    gradient = np.array([slope(hb, HZ, q, name) / 2 for name in ("n0", "mu")])
    mean = np.array([p, MU])
    for g, step in zip(gradient, 1e-4 * np.diag(mean)):
        values = []
        for pressure, mu in (mean - step, mean + step):
            values.append(amplitude(solve(problem(pressure, mu=mu), HZ, q)) / 2)
        fd = (values[1] - values[0]) / (2 * step.sum())
        np.testing.assert_allclose(g, fd, rtol=5e-5, atol=1e-7)
    return q, amplitude(q) / 2, gradient


def moments(p, order, base):
    """逐点重求 HB / Inspect opening time and compare both seeds at extreme nodes."""
    q, a, gradient = base
    mean = np.array([p, MU])
    points, weights = quadrature(mean, order)
    rows = []
    for i, ((pressure, mu), weight) in enumerate(zip(points, weights)):
        hb = problem(pressure, mu=mu)
        x = solve(hb, HZ, q)
        if i in (0, order - 1, order**2 - order, order**2 - 1):
            np.testing.assert_allclose(x.numpy(), solve(hb, HZ).numpy(), rtol=1e-7, atol=1e-7)
        residual = hb.equilibrium(x, hb.scalar(tau * HZ), False)[0].abs().max().item()
        if not residual < 1e-7:
            raise ArithmeticError(f"Large HB residual {residual}")
        state = contact(hb, x)
        rows.append(
            dict(
                mean_p_N=p,
                order=order,
                p_N=pressure,
                mu=mu,
                weight=weight,
                amplitude_um=amplitude(x) / 2,
                open_fraction=state["open"],
                slip_fraction=state["slip"],
                residual_N=residual,
            )
        )
    values = np.array([r["amplitude_um"] for r in rows])
    average = weights @ values
    sd = np.sqrt(weights @ (values - average) ** 2)
    linear_sd = np.linalg.norm(gradient * CV * mean)
    # 全粘着时标准差可低至舍入误差，低于求解精度不报告相对偏差。
    # Suppress the ratio when the variation falls below the HB tolerance.
    bias = 100 * (linear_sd / sd - 1) if sd > 1e-10 * average else None
    summary = dict(
        hz=HZ,
        mean_p_N=p,
        mean_mu=MU,
        cv_p=CV[0],
        cv_mu=CV[1],
        order=order,
        dA_dp=gradient[0],
        dA_dmu=gradient[1],
        linear_mean_um=a,
        mean_um=average,
        linear_sd_um=linear_sd,
        sd_um=sd,
        sd_bias_percent=bias,
        mean_open_fraction=weights @ [r["open_fraction"] for r in rows],
    )
    return summary, rows


def section(p, base):
    """仅作截面图，统计量使用完整二维求积 / Slice at fixed μ, not a probability sample."""
    q, a, gradient = base
    for pressure in p * np.linspace(0.7, 1.3, 61):
        hb = problem(pressure, mu=MU)
        x = solve(hb, HZ, q)
        yield dict(
            mean_p_N=p,
            p_N=pressure,
            mu=MU,
            amplitude_um=amplitude(x) / 2,
            linear_um=a + gradient[0] * (pressure - p),
            open_fraction=contact(hb, x)["open"],
        )


def main():
    from examples.shroud.output import COLORS, plot, save, table

    summaries, samples, sections = [], [], []
    fig, axes = plot(2, 2, width=12)
    fig.suptitle(
        "EO4   /   Tuned shrouds at 2725 Hz     •     Independent lognormal inputs"
        "     •     CV of preload 10%, friction 5%",
        weight="bold",
    )
    for (top, bottom), p, label in zip(axes.T, (0.5, 0.085), ("Stick–slip", "Near lift-off")):
        base = nominal(p)
        for order in ORDERS:
            result, rows = moments(p, order, base)
            summaries.append(result)
            samples.extend(rows)
        case = summaries[-len(ORDERS) :]
        print(
            f"{label}, {p} N, mean {case[-1]['mean_um']:.6g} µm, "
            f"SD {case[-1]['sd_um']:.6g} µm, first-order bias {case[-1]['sd_bias_percent']:+.2f}%"
        )
        curve = list(section(p, base))
        sections.extend(curve)
        pressure = np.array([r["p_N"] for r in curve])
        amp = np.array([r["amplitude_um"] for r in curve])
        opening = np.array([r["open_fraction"] for r in curve]) > 0
        top.plot(pressure, amp, lw=2.5, label="HB re-solve")
        top.plot(pressure, [r["linear_um"] for r in curve], "--", lw=2, label="First order")
        if opening.any():
            top.scatter(pressure[opening], amp[opening], s=14, c=COLORS[2], label="Lift-off")
        top.axvline(p, color="#758699", ls=":")
        top.set(
            title=f"{label}    /    Mean preload {p:g} N",
            xlabel="Preload (N) at μ = 0.30",
            ylabel="Blade axial amplitude (µm)",
        )
        top.ticklabel_format(axis="y", useOffset=False)
        top.legend(frameon=False)
        sd = [case[-1]["linear_sd_um"], *[r["sd_um"] for r in case]]
        bars = bottom.bar(
            ["First order", *[f"{n} × {n}" for n in ORDERS]],
            sd,
            color=[COLORS[1], *([COLORS[0]] * len(case))],
            width=0.65,
        )
        bottom.bar_label(bars, fmt="%.6f", padding=4)
        bottom.set(
            ylim=(0, 1.2 * max(sd)),
            xlabel="Gauss–Hermite nodes for full HB",
            ylabel="Amplitude standard deviation (µm)",
            title=f"First-order bias vs {ORDERS[-1]} × {ORDERS[-1]}     {case[-1]['sd_bias_percent']:+.1f}%",
        )
    table(PAPER, "stochastic", summaries)
    table(PAPER, "quadrature", samples)
    table(PAPER, "preload", sections)
    save(PAPER, "stochastic", fig)


if __name__ == "__main__":
    main()
