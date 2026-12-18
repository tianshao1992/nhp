"""GT2007-27981, Eqs. (3), (4), (24). Synthetic two-mass Jenkins oscillator."""

from math import tau
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.analysis.sensitivity import SensitivitySolver
from nhp.forces import Friction
from nhp.tools.Results import write_csv

OUT = Path(__file__).parent / "results"
NOMINAL = np.array([0.3, 100.0])
STD = 0.05 * NOMINAL


def problem(mu, kx):
    model = Model(K=[[200, -100], [-100, 140]], M=np.eye(2), C=0.7 * np.eye(2))
    friction = Friction((1,), kx=kx, ky=0, mu=mu, n0=200, a0=0, integration="event")
    return HarmonicBalance(
        model,
        HarmonicLoad((0,), sine=100),
        friction,
        HBConfig(harmonics=5, samples=128, derivatives="analytic"),
    )


def peak(q, dof=0):
    """全波形绝对位移峰值 / Refine the discrete peak on a continuous phase interval."""
    pairs = q.numpy().reshape(-1, 2, 2)[:, :, dof]
    z = pairs[:, 0] - 1j * pairs[:, 1]
    h = np.arange(len(z))

    def response(theta):
        return np.real(np.exp(1j * np.outer(theta, h)) @ z)

    step = tau / 128
    center = np.argmax(abs(response(step * np.arange(128)))) * step
    result = minimize_scalar(
        lambda theta: -abs(response(theta)[0]),
        bounds=(center - step, center + step),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return -result.fun


def nominal(w, seed=None):
    """沿周期响应求梯度与 Hessian / Include the change in peak phase."""
    p = problem(*NOMINAL)
    q = NewtonSolver(p, max_iter=36, max_err=1e-11).solve_w_X(w, X0=seed)
    s = SensitivitySolver(p)
    x, xx = s.solve2(w, q, ("mu", "mu"))
    y, yy = s.solve2(w, q, ("kx", "kx"))
    _, xy = s.solve2(w, q, ("mu", "kx"))
    gradient = np.array([float(s.sen1_cal(q, d)[0]) for d in (x, y)])
    h11 = float(s.sen2_cal(q, x, xx)[0])
    h22 = float(s.sen2_cal(q, y, yy)[0])
    h12 = float(s.sen2_cal(q, x, xy, dXdp2=y)[0])
    return q, peak(q), gradient, np.array([[h11, h12], [h12, h22]])


def evaluate(w, q, parameters):
    p = problem(*parameters)
    x = NewtonSolver(p, max_iter=36, max_err=1e-11).solve_w_X(w, X0=q)
    return peak(x), peak(x, 1) * parameters[1] > 200 * parameters[0]


def gaussian_moments(a, gradient, hessian):
    """二阶多项式在独立正态变量下的矩 / Exact moments of the Taylor polynomials."""
    h = hessian * np.outer(STD, STD)
    var = np.sum((gradient * STD) ** 2)
    return a, np.sqrt(var), a + np.trace(h) / 2, np.sqrt(var + np.sum(h * h) / 2)


def reference(w, q, order=5):
    """高斯求积，每一点重新求解 / Direct tensor Gauss-Hermite quadrature."""
    x, weights = hermegauss(order)
    points = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    weights = np.outer(weights, weights).ravel() / tau
    samples = np.array([evaluate(w, q, NOMINAL + STD * point) for point in points])
    mean = weights @ samples[:, 0]
    deviation = np.sqrt(weights @ (samples[:, 0] - mean) ** 2)
    return mean, deviation, weights @ samples[:, 1]


def density(w, q, a, gradient):
    """式 (24) 正态与均匀分布卷积 / Independent scrambled Sobol full-HB check."""
    points = qmc.Sobol(d=2, scramble=True, seed=2007).random_base2(8)
    parameters = NOMINAL + STD * np.column_stack([ndtri(points[:, 0]), 2 * points[:, 1] - 1])
    values = np.array([evaluate(w, q, b)[0] for b in parameters])
    sigma, halfwidth = abs(gradient * STD)
    if min(sigma, halfwidth) <= 0:
        raise ValueError("Both parameters must be active for this convolution")
    width = max(1.1 * max(abs(values - a)), 5 * sigma + halfwidth)
    t = np.linspace(-width, width, 401)
    pdf = (ndtr((t + halfwidth) / sigma) - ndtr((t - halfwidth) / sigma)) / (2 * halfwidth)
    samples = [dict(omega=w, mu=b[0], kx=b[1], peak=value) for b, value in zip(parameters, values)]
    return a + t, pdf, values, samples


def main():
    rows = []
    comparisons = []
    refinements = []
    sample_rows = []
    density_rows = []
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    fig.suptitle("Stochastic forced response  /  synthetic two-mass friction system")
    seed = None
    for w in np.linspace(6, 15, 37):
        seed, a, g, h = nominal(w, seed)
        m1, s1, m2, s2 = gaussian_moments(a, g, h)
        mean, sd, slip = reference(w, seed)
        if w in (7.5, 8.5, 11.0):
            fine_mean, fine_sd, fine_slip = reference(w, seed, order=9)
            refinements.append(
                dict(
                    omega=w,
                    mean5=mean,
                    mean9=fine_mean,
                    sd5=sd,
                    sd9=fine_sd,
                    slip5=slip,
                    slip9=fine_slip,
                )
            )
        rows.append(
            dict(
                omega=w,
                nominal=a,
                da_dmu=g[0],
                da_dkt=g[1],
                d2a_dmu2=h[0, 0],
                d2a_dmudkt=h[0, 1],
                d2a_dkt2=h[1, 1],
                mean1=m1,
                sd1=s1,
                mean2=m2,
                sd2=s2,
                mean_hb=mean,
                sd_hb=sd,
                slip_probability=slip,
            )
        )
        for scale in (-0.1, 0.1):
            delta = np.array([scale * NOMINAL[0], 0.0])
            actual, _ = evaluate(w, seed, NOMINAL + delta)
            comparisons.append(
                dict(
                    omega=w,
                    relative_mu=scale,
                    hb=actual,
                    linear=a + g @ delta,
                    quadratic=a + g @ delta + delta @ h @ delta / 2,
                )
            )
        if w in (8.5, 11.0):
            x, pdf, values, samples = density(w, seed, a, g)
            sample_rows.extend(samples)
            density_rows.extend(dict(omega=w, peak=t, density=d) for t, d in zip(x, pdf))
            ax = axes[2, int(w == 11)]
            ax.hist(values, bins=20, density=True, label="Full HB, Sobol", color="#b6d8cc")
            ax.plot(x, pdf, color="#a84134", label="Linear PDF")
            ax.set(
                xlabel="Peak displacement",
                ylabel="Density",
                title=f"Normal + uniform, ω = {w:g} rad/s",
            )

    write_csv(OUT / "moments.csv", rows)
    write_csv(OUT / "refinement.csv", refinements)
    write_csv(OUT / "friction_shift.csv", comparisons)
    write_csv(OUT / "pdf.csv", density_rows)
    write_csv(OUT / "sobol.csv", sample_rows)
    for ax, scale in zip(axes[0], (-0.1, 0.1)):
        data = [r for r in comparisons if r["relative_mu"] == scale]
        for key, style in zip(("hb", "linear", "quadratic"), ("k-", "C0--", "C3:")):
            ax.plot([r["omega"] for r in data], [r[key] for r in data], style, label=key)
        ax.set(title=f"Friction change {scale:+.0%}", ylabel="Peak displacement")
    for suffix, style in zip(("_hb", "1", "2"), ("k-", "C0--", "C3:")):
        mean = np.array([r["mean" + suffix] for r in rows])
        sd = np.array([r["sd" + suffix] for r in rows])
        freq = [r["omega"] for r in rows]
        label = "Full HB, quadrature" if suffix == "_hb" else f"Taylor {suffix}"
        axes[1, 0].plot(freq, mean, style, label=label)
        axes[1, 1].plot(freq, 100 * sd / mean, style, label=label)
    axes[1, 0].set(title="Normal + normal", ylabel="Mean peak displacement")
    axes[1, 1].set(title="Normal + normal", ylabel="Coefficient of variation (%)")
    for ax in axes[:2].flat:
        ax.set_xlabel("Angular frequency (rad/s)")
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "stochastic.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
