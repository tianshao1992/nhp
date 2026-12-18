"""Petrov (2009), Eqs. (29)–(37) / 八叶盘受迫响应对有界接触参数扰动的稳健性。

各扇区共享一组参数，不引入逐片失谐。Each trial changes preload and friction
on every sector together. This tuned EO4 study uses the NDCSI4 H8 model.
"""

from itertools import product
from math import tau

import numpy as np

from examples.shroud.model import problem
from examples.shroud.response import amplitude, slope, solve
from nhp.analysis import SensitivitySolver

PAPER = "2009_response_robustness"
NOMINAL = np.array([1.15, 0.30])  # N, dimensionless
BOUNDS = np.array([0.05, 0.05])


def local(hb, hz, q):
    """A = ‖y‖/2, y = [a₁,b₁]. Derivatives use fractional changes δ of p and μ.

    A_ij = (y·y_ij + y_i·y_j − 4 A_i A_j) / (2 ‖y‖).
    """
    solver = SensitivitySolver(hb)
    w = hb.scalar(tau * hz)
    dp, dpp = solver.solve2(w, q, ("n0", "n0"))
    dm, dmm = solver.solve2(w, q, ("mu", "mu"))
    _, dpm = solver.solve2(w, q, ("n0", "mu"))
    idx = hb.harmonic_slice(0, 1)
    y, yp, ym, ypp, ypm, ymm = [u.numpy()[0, idx] for u in (q, dp, dm, dpp, dpm, dmm)]
    dy = np.stack((yp, ym))
    ddy = np.array([[ypp, ypm], [ypm, ymm]])
    scale = 2 * amplitude(q)
    grad = dy @ y / scale
    hess = (ddy @ y + dy @ dy.T - 4 * np.outer(grad, grad)) / scale
    # 用独立的一阶接口核对参数次序 / Cross-check the standalone implicit derivative.
    np.testing.assert_allclose(grad, [slope(hb, hz, q, n) / 2 for n in ("n0", "mu")], atol=1e-9)
    b = np.array([hb.scalar(hb.fn.n0).item(), hb.scalar(hb.fn.mu).item()])
    return grad * b, hess * np.outer(b, b)


def perturb(hz, delta, seed, *, restart=False):
    """完整重求，用冷启动核查所在分支 / Compare Fourier coefficients from two starts."""
    p, mu = NOMINAL * (1 + delta)
    hb = problem(p, mu=mu)
    q = solve(hb, hz, seed)
    mismatch = None
    if restart:
        cold = solve(hb, hz)
        mismatch = ((q - cold).norm() / q.norm()).item()
        if not mismatch < 1e-7:
            raise ArithmeticError(f"Different solutions at {hz} Hz, {delta=}")
    return amplitude(q) / 2, mismatch


def differences(hz, q, grad, hess, step=1e-3):
    """两个坐标和混合方向 / Verify both orders from central differences of full HB solves."""
    a = amplitude(q) / 2
    for name, direction in zip(("p", "mu", "both"), ([1, 0], [0, 1], [1, 1])):
        v = np.array(direction)
        left, right = [perturb(hz, d * step * v, q)[0] for d in (-1, 1)]
        exact = np.array([grad @ v, v @ hess @ v])
        fd = np.array([(right - left) / (2 * step), (left + right - 2 * a) / step**2])
        scaled = abs(fd - exact) / np.maximum(a, abs(exact))
        if not (scaled[0] < 2e-4 and scaled[1] < 2e-3):
            raise ArithmeticError(f"Unreliable local derivatives at {hz} Hz: {scaled}")
        yield dict(
            hz=hz,
            direction=name,
            step=step,
            first=exact[0],
            first_fd=fd[0],
            second=exact[1],
            second_fd=fd[1],
            scaled_first=scaled[0],
            scaled_second=scaled[1],
        )


def calculate(frequencies):
    """在盒子各面寻找二次模型极值 / Check the surrogate extremum and all four corners."""
    from .run import worst_case

    hb = problem(NOMINAL[0], mu=NOMINAL[1])
    corners = np.array(list(product((-1, 1), repeat=2))) * BOUNDS
    rows, samples, checks = [], [], []
    q = None
    for i, hz in enumerate(frequencies):
        q = solve(hb, hz, q)
        a = amplitude(q) / 2
        g, h = local(hb, hz, q)
        if i % 5 == 0:
            checks.extend(differences(hz, q, g, h))
        worst, deviation = worst_case(g, h, BOUNDS)
        trials = []
        for d in np.unique(np.vstack((corners, worst)), axis=0):
            actual, mismatch = perturb(hz, d, q, restart=True)
            linear = a + g @ d
            quadratic = linear + 0.5 * d @ h @ d
            trials.append([actual, abs(linear - actual), abs(quadratic - actual)])
            samples.append(
                dict(
                    hz=hz,
                    delta_p=d[0],
                    delta_mu=d[1],
                    nominal_um=a,
                    linear_um=linear,
                    quadratic_um=quadratic,
                    resolved_um=actual,
                    restart_relative_error=mismatch,
                )
            )
        values, err1, err2 = np.array(trials).T
        # R = 100 (1 − max |ΔA| / A). 重算曲线只覆盖列出的有限样本。
        rows.append(
            dict(
                hz=hz,
                nominal_um=a,
                sampled_min_um=values.min(),
                sampled_max_um=values.max(),
                linear_R=100 * (1 - abs(g) @ BOUNDS / a),
                quadratic_R=100 * (1 - abs(deviation) / a),
                sampled_R=100 * (1 - max(abs(values - a)) / a),
                linear_error_pct=100 * max(err1) / a,
                quadratic_error_pct=100 * max(err2) / a,
                worst_delta_p=worst[0],
                worst_delta_mu=worst[1],
            )
        )
    return rows, samples, checks


def main():
    from examples.shroud.output import COLORS, plot, save, table

    hz = np.arange(2660.0, 2781.0, 2.0)
    rows, samples, checks = calculate(hz)
    table(PAPER, "robustness", rows)
    table(PAPER, "perturbations", samples)
    table(PAPER, "differences", checks)
    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    top, low = data["nominal_um"].argmax(), data["sampled_R"].argmin()
    print(
        f"Grid peak {hz[top]} Hz, minimum sampled robustness {data['sampled_R'][low]:.4f}%"
        f" at {hz[low]} Hz"
    )
    fig, (a, b, c) = plot(1, 3, width=14)
    fig.suptitle(
        "EO4   /   Tuned shrouds     •     Preload 1.15 N and friction coefficient 0.30"
        "     •     Both bounded by ±5%",
        weight="bold",
    )
    a.fill_between(
        hz,
        data["sampled_min_um"],
        data["sampled_max_um"],
        color=COLORS[0],
        alpha=0.16,
        label="Re-solved range",
    )
    a.plot(hz, data["nominal_um"], color=COLORS[0], lw=2, label="Nominal")
    a.set(ylabel="Blade axial amplitude (µm)", title=f"Grid peak at {hz[top]:g} Hz")
    b.plot(hz, data["linear_R"], "--", color=COLORS[1], lw=2, label="First order")
    b.plot(hz, data["quadratic_R"], color=COLORS[2], lw=2, label="Second order")
    b.plot(hz, data["sampled_R"], "o", ms=3, mfc="white", mec=COLORS[0], label="HB samples")
    b.set(ylabel="Robustness (%)", title=f"Lowest sampled robustness at {hz[low]:g} Hz")
    for ax, i in [(a, top), (b, low)]:
        ax.axvline(hz[i], color="#758699", ls=":")
    c.plot(hz, data["linear_error_pct"], "--", color=COLORS[1], lw=2, label="First order")
    c.plot(hz, data["quadratic_error_pct"], color=COLORS[2], lw=2, label="Second order")
    c.set(title="Largest prediction error at tested points", ylabel="Error / nominal amplitude (%)")
    for ax in (a, b, c):
        ax.set_xlabel("Frequency (Hz)")
        ax.legend(frameon=False)
    save(PAPER, "robustness", fig)


if __name__ == "__main__":
    main()
