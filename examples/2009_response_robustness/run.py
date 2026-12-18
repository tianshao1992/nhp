"""Petrov (2009), Eqs. (8)–(9), (17)–(25), (29)–(37) / 两自由度方法验证。"""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from examples.peak_support import figure, save
from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.analysis.sensitivity import SensitivitySolver
from nhp.forces import Gap

OUTPUT = Path(__file__).with_name("results")
CONFIG = HBConfig(harmonics=6, samples=512, derivatives="analytic")
PARAMETERS = ("K11", "M22", "C11", "F")
BOUNDS = np.array([0.01, 0.01, 0.02, 0.01])


def system(delta=(0, 0, 0, 0)):
    """自设双质量模型 / delta contains fractional changes, e.g. 0.01 for +1%."""
    k, m, c, f = 1 + np.asarray(delta)
    model = Model(
        K=[[40 * k, -10], [-10, 20]], M=[[2, 0], [0, m]], C=[[0.9 * c, -0.1], [-0.1, 0.7]]
    )
    load = HarmonicLoad((0,), cosine=2 * f)
    gap = Gap((1,), g=0.01, k=12, integration="event")
    return HarmonicBalance(model, load, gap, CONFIG)


def solve(problem, omega, seed=None):
    return NewtonSolver(problem, max_iter=32, max_err=1e-13).solve_w_X(omega, X0=seed)


def peak(problem, q):
    """g = max |x₂(θ)|. Apply the peak linear functional to q itself."""
    return float(SensitivitySolver(problem).sen1_cal(q, q, DOFs=(1,))[0])


def partials(problem, w):
    """式 (18)–(19) / Assemble exact structural partials in the same harmonic layout."""
    zero = np.zeros((2, 2))
    directions = [
        Model(K=np.diag([40, 0]), M=zero, C=zero),
        Model(K=zero, M=np.diag([0, 1]), C=zero),
        Model(K=zero, M=zero, C=np.diag([0.9, 0])),
        Model(K=zero, M=zero, C=zero),
    ]
    dA = torch.stack([d.harmonics(problem.Nh).get_A(w)[0] for d in directions])
    df = dA.new_zeros(len(directions), problem.size)
    df[-1] = HarmonicLoad((0,), cosine=2).bind(problem.Nh, problem.Nf).get_f(w)[0]
    return dA, df


def sensitivities(problem, omega, q):
    """式 (8)–(9) / Reuse one factorization for four directions and all mixed terms."""
    w = problem.scalar(omega)
    _, J = problem.equilibrium(q, w, True)
    lu = torch.linalg.lu_factor(J[0])
    dA, df = partials(problem, w)
    dq = torch.linalg.lu_solve(*lu, (df - dA @ q[0]).T)
    # J q_ij = −A_j q_i − (A_i + D_q F_q [q_i]) q_j.
    rhs = []
    for i, qi in enumerate(dq.T):
        derivative = problem.aft.get_jacobian(vec2=qi[None])[0]
        rhs.append(-(dA @ qi).T - (dA[i] + derivative) @ dq)
    d2q = torch.linalg.lu_solve(*lu, torch.cat(rhs, dim=1)).reshape(problem.size, 4, 4)

    # 式 (22)–(24) 中的相位修正由库完成 / Account for movement of the maximizing phase.
    s = SensitivitySolver(problem)
    grad = np.empty(4)
    hess = np.empty((4, 4))
    for i, qi in enumerate(dq.T):
        grad[i] = s.sen1_cal(q, qi, DOFs=(1,))[0]
        for j in range(i + 1):
            value = s.sen2_cal(q, qi, d2q[:, i, j], DOFs=(1,), dXdp2=dq[:, j])[0]
            hess[i, j] = hess[j, i] = float(value)
    return dq, d2q, grad, hess


def worst_case(grad, hess, bounds):
    """式 (35)–(37) / Enumerate all faces, including vertices and the interior."""
    candidates = []
    for active in product((-1, 0, 1), repeat=len(grad)):
        change = bounds * active
        free = np.flatnonzero(np.asarray(active) == 0)
        if len(free):
            block = hess[np.ix_(free, free)]
            try:
                change[free] = np.linalg.solve(block, -(grad + hess @ change)[free])
            except np.linalg.LinAlgError:
                # A stationary flat direction extends to a lower dimensional face.
                continue
            if np.any(abs(change) > bounds):
                continue
        candidates.append(change)
    x = np.asarray(candidates)
    deviations = x @ grad + 0.5 * (x * (x @ hess)).sum(axis=1)
    i = abs(deviations).argmax()
    return x[i], deviations[i]


def check_derivatives(omega, q, g, data, step=1e-4):
    """每次都重建模型并完整求解 / Central differences of independently re-solved states."""
    dq, d2q, grad, hess = data
    directions = [*np.eye(4), np.array([1.0, -1.0, 1.0, -1.0])]
    for label, v in zip((*PARAMETERS, "combined"), directions):
        minus, plus = system(-step * v), system(step * v)
        left, right = solve(minus, omega, q), solve(plus, omega, q)
        a, b = peak(minus, left), peak(plus, right)
        first = (right - left)[0].numpy() / (2 * step)
        second = (right + left - 2 * q)[0].numpy() / step**2
        for order, exact, fd, dg, approx in [
            (1, dq.numpy() @ v, first, grad @ v, (b - a) / (2 * step)),
            (2, v @ d2q.numpy() @ v, second, v @ hess @ v, (a + b - 2 * g) / step**2),
        ]:
            yield dict(
                omega=omega,
                direction=label,
                order=order,
                step=step,
                q_relative_error=np.linalg.norm(exact - fd) / np.linalg.norm(exact),
                g_derivative=dg,
                g_fd=approx,
                g_error_scaled=abs(dg - approx) / g,
            )


def check_box(omega, q, g, grad, hess, worst):
    """Check each corner, plus the worst point of the quadratic approximation."""
    corners = np.array(list(product((-1, 1), repeat=4))) * BOUNDS
    for v in np.unique(np.vstack((corners, worst)), axis=0):
        case = system(v)
        actual = peak(case, solve(case, omega, q))
        linear = g + grad @ v
        quadratic = linear + 0.5 * v @ hess @ v
        yield dict(
            omega=omega,
            **dict(zip(PARAMETERS, v)),
            nominal=g,
            linear=linear,
            quadratic=quadratic,
            resolved=actual,
        )


def calculate():
    rows, differences, samples = [], [], []
    problem = system()
    q = None
    for i, omega in enumerate(np.linspace(3.2, 6.2, 121)):
        q = solve(problem, omega, q)
        g = peak(problem, q)
        data = sensitivities(problem, omega, q)
        _, _, grad, hess = data
        worst, deviation = worst_case(grad, hess, BOUNDS)
        first = 100 * (1 - abs(grad) @ BOUNDS / g)
        second = 100 * (1 - abs(deviation) / g)
        residual, _ = problem.equilibrium(q, problem.scalar(omega), False)
        row = dict(
            omega=omega, peak=g, R1=first, R2=second, residual_inf=residual.abs().max().item()
        )
        for j, name in enumerate(PARAMETERS):
            _, delta = worst_case(grad[j : j + 1], hess[j : j + 1, j : j + 1], BOUNDS[j : j + 1])
            row["s_" + name] = grad[j] / g
            row["R_" + name] = 100 * (1 - abs(delta) / g)
            row["worst_" + name] = worst[j]
        rows.append(row)
        if i % 10 == 0 or i == 18:  # Also verify the observed minimum at 3.65 rad/s.
            differences.extend(check_derivatives(omega, q, g, data))
            samples.extend(check_box(omega, q, g, grad, hess, worst))
    return rows, differences, samples


def plot(rows, samples):
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    omega = [r["omega"] for r in rows]
    axes[0].plot(omega, [r["peak"] for r in rows], color="#163F5D", lw=2)
    axes[0].set_ylabel(r"$g=\max |x_2|$")
    axes[0].set_title("Two-DOF gap oscillator   |   Method check with chosen inputs")
    for name in PARAMETERS:
        axes[1].plot(omega, [r["s_" + name] for r in rows], label=name)
    axes[1].set_ylabel("Relative sensitivity")
    axes[2].plot(omega, [r["R1"] for r in rows], "--", label="Linear")
    axes[2].plot(omega, [r["R2"] for r in rows], label="Quadratic")
    for w in sorted({s["omega"] for s in samples}):
        block = [s for s in samples if s["omega"] == w]
        R = 100 * (1 - max(abs(s["resolved"] / s["nominal"] - 1) for s in block))
        axes[2].plot(
            w,
            R,
            "o",
            color="#142838",
            mfc="none",
            label="Re-solved samples" if w == samples[0]["omega"] else None,
        )
    axes[2].set(ylabel="Joint robustness (%)", xlabel=r"$\omega$ (rad/s)")
    figure(OUTPUT, "robustness", fig)


def main():
    rows, differences, samples = calculate()
    save(OUTPUT, "response", rows)
    save(OUTPUT, "derivatives", differences)
    save(OUTPUT, "perturbations", samples)
    plot(rows, samples)
    worst = min(rows, key=lambda r: r["R2"])
    print(f"Min R2 = {worst['R2']:.4f}% at {worst['omega']:.4f} rad/s")
    for order in [1, 2]:
        print(
            "Max relative coefficient error",
            order,
            max(r["q_relative_error"] for r in differences if r["order"] == order),
        )
    for key in ["linear", "quadratic"]:
        print(
            key,
            "max error / nominal",
            max(abs(r[key] - r["resolved"]) / r["nominal"] for r in samples),
        )


if __name__ == "__main__":
    main()
