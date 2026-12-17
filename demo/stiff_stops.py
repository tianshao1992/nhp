"""三自由度单侧刚性限位 / Five responses of a three-mass chain with stiff stops."""

import argparse
from pathlib import Path

import numpy as np
import torch

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Gap
from nhp.forces.auto.gap import contact_intervals
from nhp.harmonic import solve_linear
from nhp.solver import NewtonSolver
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv

GAPS = (1e-3, 0.65e-3, 0.45e-3)
OMEGA = 96.0
NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)


def build(derivatives="analytic", *, harmonics=5, stiffness=1e12):
    """SI units: kg, m, s. Each mass can hit its own stop."""
    model = Model(
        M=np.eye(3),
        C=5.5 * np.eye(3),
        K=[[6000, -2000, 0], [-2000, 8500, -2500], [0, -2500, 11000]],
    )
    gaps = model.M.new_tensor(GAPS)[:, None]
    fn = Gap((0, 1, 2), g=gaps, k=stiffness, integration="event")
    fl = HarmonicLoad((0,), sine=1.5)
    return HarmonicBalance(model, fl, fn, HBConfig(harmonics, 1024, derivatives))


def continuation(stiffness=1e12):
    # 加权弧长以 mm 度量位移。Scale the metre-valued coefficients to millimetres.
    direct = stiffness == 1e12
    return FrequencySweep(
        40 if direct else 130,
        130 if direct else 40,
        probe=41.5 if direct else 128.5,
        secant=True,
        endpoints=True,
        weight=1000,
        weight_w=0.035,
        max_step=36,
        min_step=1e-12,
        max_err=1e-8,
        max_iter=32 if direct else 22,
        newton_options=dict(max_iter=35, max_err=1e-8),
    )


def intersections(problem, frequencies, coefficients, omega=OMEGA):
    """逐次穿越截面时定频复解 / Correct each crossing, preserving branch order."""
    delta = np.asarray(frequencies) - omega
    solver = NewtonSolver(problem, max_iter=40, max_err=1e-8)
    for i in np.flatnonzero((delta[:-1] >= 0) != (delta[1:] >= 0)):
        j = i if abs(delta[i]) < abs(delta[i + 1]) else i + 1
        # 频率增量受限，避免初值脱离窄接触窗。Stay inside the local Newton basin.
        q = problem.coefficients(coefficients[j])
        steps = max(1, int(np.ceil(abs(delta[j]) / 0.02)))
        w = frequencies[j]
        for target in np.linspace(w, omega, steps + 1)[1:]:
            _, jac = problem.equilibrium(q, problem.scalar(w), True, frequency=True)
            slope = solve_linear(jac[:, :, :-1], -jac[:, :, -1:])
            q = solver.solve_w_X(target, X0=q + (target - w) * slope)
            w = target
        yield q


def mean_force(pairs, gap, stiffness):
    """交叉验证区间积分 / Independent Gauss rule on the detected contact intervals."""
    intervals = contact_intervals(pairs, gap=gap).numpy()
    n = np.arange(len(pairs))
    a, b = pairs.numpy().T
    mean = 0.0
    for left, right in intervals:
        half = (right - left) / 2
        theta = left + half * (1 + NODES)
        angles = np.outer(theta, n)
        x = np.cos(angles) @ a + np.sin(angles) @ b
        mean += half * (WEIGHTS @ (x - gap)) * stiffness / (2 * np.pi)
    return mean, np.diff(intervals, axis=1).sum()


def check_section(h, seeds):
    """同一点两套切线，升刚度时分别重求解。Compare like-for-like on each branch."""
    if len(seeds) != 5:
        raise RuntimeError(f"Expected five crossings at {OMEGA} rad/s")
    seeds = list(seeds)
    for k in (1e10, 1e11, 1e12):
        model = build(harmonics=h, stiffness=k)
        other = build("ad", harmonics=h, stiffness=k)
        newton = NewtonSolver(model, max_iter=35, max_err=1e-8)
        auto = NewtonSolver(other, max_iter=35, max_err=1e-8)
        for j, seed in enumerate(seeds):
            x = newton.solve_w_X(OMEGA, X0=seed)
            y = auto.solve_w_X(OMEGA, X0=seed)
            seeds[j] = x
            w = model.scalar(OMEGA)
            _, ja = model.equilibrium(x, w, True)
            _, jb = other.equilibrium(x, w, True)
            diff = np.linalg.norm((ja - jb).numpy()) / np.linalg.norm(ja.numpy())
            error = (x - y).abs().max().item()
            if diff > 1e-6 or error > 1e-9:
                raise RuntimeError("Check the two derivative backends")
            for dof, g in enumerate(GAPS):
                pairs = x.view(-1, 2, 3)[:, :, dof]
                gauss, width = mean_force(pairs, g, k)
                mean = model.aft.get_vector()[0, dof].item()
                if abs(mean - gauss) > 1e-7:
                    raise RuntimeError("Check the projected mean force")
                yield dict(
                    H=h,
                    k_N_m=k,
                    branch=j + 1,
                    stop=dof + 1,
                    amplitude_mm=1000 * pairs[1].norm().item(),
                    contact_rad=width,
                    mean_N=mean,
                    gauss_N=gauss,
                    sampled_N=model.aft.f_time[dof].mean().item(),
                    tangent_relative=diff,
                    q_diff_m=error,
                    residual_N=newton.last_info.residual_norm,
                    ad_residual_N=auto.last_info.residual_norm,
                )


def trace(h, k):
    problem = build(harmonics=h, stiffness=k)
    states = list(continuation(k).steps(problem))
    w = np.array([float(freq) for freq, _, _ in states])
    seeds = list(intersections(problem, w, [x for _, x, _ in states]))
    rows = []
    for freq, x, info in states:
        a = 1000 * np.linalg.norm(x.numpy().reshape(-1, 2, 3)[1], axis=0)
        rows.append(
            dict(
                H=h,
                k_N_m=k,
                omega_rad_s=float(freq),
                x1_mm=a[0],
                x2_mm=a[1],
                x3_mm=a[2],
                residual_N=info.residual_norm,
            )
        )
    print(
        f"H={h}, k={k:g}: {len(rows)} points, {len(seeds)} crossings at {OMEGA:g} rad/s", flush=True
    )
    return rows, seeds


def pulses(q):
    """逐个放大夹住接触的网格单元。Zoom in on the actual grid cells bracketing contact."""
    theta = 2 * np.pi / 1024
    for i, gap in enumerate(GAPS):
        pairs = q.view(-1, 2, 3)[:, :, i]
        spans = contact_intervals(pairs, gap=gap).numpy() / theta
        if len(spans) != 1:
            raise RuntimeError("Expected one contact interval per stop")
        start = int(np.floor(spans[0, 0]))
        end = int(np.ceil(spans[0, 1]))
        grid = np.linspace(start, end, 301)
        angles = np.outer(grid * theta, np.arange(len(pairs)))
        a, b = pairs.numpy().T
        force = 1e12 * np.maximum(np.cos(angles) @ a + np.sin(angles) @ b - gap, 0)
        yield grid, force


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=result_dir(__file__))
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument(
        "--refine", action="store_true", help="Check H=9 via stiffness continuation"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, direct = trace(5, 1e12)
    # 反向扫频，再逐级增刚度。Reach the same section by a different route.
    baseline, seeds = trace(5, 1e10)
    checks = list(check_section(5, seeds))
    if len(direct) != 5:
        raise RuntimeError("Missing section crossings")
    for r in checks:
        if r["k_N_m"] == 1e12:
            q = direct[-r["branch"]]
            amplitude = q.view(-1, 2, 3)[1, :, r["stop"] - 1].norm().item()
            if abs(amplitude * 1000 - r["amplitude_mm"]) > 1e-6:
                raise RuntimeError("The two continuation paths disagree")
    if args.refine:
        fine, seeds = trace(9, 1e10)
        baseline.extend(fine)
        checks.extend(check_section(9, seeds))
    # 按降频顺序编号，保留五个截面的完整系数以便复核。
    # Store the solutions in the order of the descending reference sweep.
    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output / "section.csv", np.vstack([q.numpy() for q in reversed(direct)]), delimiter=","
    )
    write_csv(args.output / "sweeps.csv", rows + baseline)
    write_csv(args.output / "checks.csv", checks)
    Display.plot_stops(
        rows,
        direct,
        list(pulses(direct[0])),
        OMEGA,
        path=args.output / "figure.png",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
