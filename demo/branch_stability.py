"""耦合振子的折返、稳定性与灵敏度 / Follow the folded response of a cubic spring."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from nhp import (
    FrequencySweep,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    NewtonSolver,
    Sensitivity,
    Stability,
)
from nhp.forces import CoupledCubic
from nhp.sensitivity import SensitivitySolver
from nhp.stability import StabilitySolver
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv

# M x'' + C x' + K x + k b (bᵀ x)³ = [F sin(ωt), 0]ᵀ
M = np.diag([1.0, 0.75])
C = 0.075 * np.eye(2)
K = np.array([[3, -1], [-1, 1]])
B = np.array([1.0, -1.0])
DRIVES = (0.1, 0.175, 0.25)


def oscillator(drive, k=1.0, derivatives="analytic"):
    model = Model(K=K, C=C, M=M)
    load = HarmonicLoad((0,), sine=drive)
    force = CoupledCubic((0, 1), k=k)
    return HarmonicBalance(model, load, force, HBConfig(7, 128, derivatives))


def relative(q):
    """相对位移的基频余弦、正弦系数 / First harmonic of x₁ − x₂."""
    return q[..., 4:8].reshape(*q.shape[:-1], 2, 2) @ B


def amplitude(q):
    return np.linalg.norm(relative(q), axis=-1)


def derivative(q, dq):
    return (relative(q) * relative(dq)).sum(axis=-1) / amplitude(q)


def trace(drive, arc_len=0.009, derivatives="analytic"):
    """沿弧长保留全部状态 / Preserve the order even when frequency reverses."""
    problem = oscillator(drive, derivatives=derivatives)
    curve = FrequencySweep(1.78, 2.75, arc_len=arc_len, endpoints=True).solve(problem)
    if curve.failure:
        raise RuntimeError(curve.failure)
    modes = Stability().solve(problem, curve)
    w, q = curve.values, curve.coefficients[:, 0]
    changes = np.flatnonzero(np.diff(modes.growth > 0))
    if len(changes) != 2:
        raise RuntimeError(f"Expected two stability transitions at F={drive}")

    # 固定频率的灵敏度在折点处奇异。Skip the two samples bracketing each transition.
    regular = np.ones(len(w), dtype=bool)
    regular[changes] = regular[changes + 1] = False
    dk = Sensitivity("k").solve(problem, curve, indices=regular).gradient["k"][:, 0]
    slope = np.full_like(w, np.nan)
    slope[regular] = derivative(q[regular], dk)
    return w, q, modes.growth, slope, changes


def fold(problem, w, q):
    """联立平衡与零特征向量方程 / R = 0, Jv = 0, vᵀv = 1."""
    n = problem.size

    def equations(z):
        omega = problem.scalar(z[n])
        v = z[n + 1 :]
        r, tangent = problem.equilibrium(problem.coefficients(z[:n]), omega, True, frequency=True)
        j = tangent.numpy()[0, :, :n]
        residual = np.r_[r.numpy()[0], j @ v, v @ v - 1]
        # D_q(Jv) is a directional Hessian. The forcing is independent of q.
        jac = np.zeros((2 * n + 1, 2 * n + 1))
        jac[:n, : n + 1] = tangent.numpy()[0]
        jac[n:-1, :n] = problem.aft.get_jacobian(vec2=problem.coefficients(v)).detach().numpy()[0]
        jac[n:-1, n] = problem.linear.get_DADw(omega).numpy()[0] @ v
        jac[n:-1, n + 1 :] = j
        jac[-1, n + 1 :] = 2 * v
        return residual, jac

    _, j = problem.equilibrium(problem.coefficients(q), problem.scalar(w), True)
    v = np.linalg.svd(j.numpy()[0])[2][-1]
    result = root(equations, np.r_[q, w, v], jac=True, tol=1e-10)
    if not result.success or np.linalg.norm(result.fun, np.inf) > 1e-8:
        raise RuntimeError(result.message)
    return result.x[n], result.x[:n]


def boundaries(first, derivatives="analytic"):
    """沿激励幅值跟踪两条折点线 / Track both folds while varying drive."""
    w, q, _, _, changes = first
    seeds = [(w[i], q[i]) for i in changes]
    rows = []
    for drive in np.linspace(DRIVES[0], DRIVES[-1], 31):
        p = oscillator(drive, derivatives=derivatives)
        seeds = [fold(p, *seed) for seed in seeds]
        if seeds[0][0] <= seeds[1][0]:
            raise RuntimeError("Distinct fold branches required")
        for side, (omega, x) in zip(("upper", "lower"), seeds):
            modes, _ = StabilitySolver(p).solve(p.scalar(omega), p.coefficients(x))
            growth = modes[:, 0].max()
            if abs(growth) > 1e-7:
                raise RuntimeError("Neutral stability check failed at the fold")
            rows.append(
                dict(drive=drive, fold=side, omega=omega, amplitude=amplitude(x), growth=growth)
            )
    return rows


def time_domain(q, drive, omega):
    """独立积分一个周期的状态和变分矩阵 / Check Floquet growth and closure."""
    pairs = q.reshape(-1, 2, 2)
    x0 = pairs[:, 0].sum(axis=0)
    v0 = omega * np.arange(len(pairs)) @ pairs[:, 1]
    initial = np.r_[x0, v0, np.eye(4).ravel()]
    period = 2 * np.pi / omega

    def rhs(t, state):
        x, v = state[:2], state[2:4]
        y = B @ x
        f = np.array([drive * np.sin(omega * t), 0.0])
        acceleration = np.linalg.solve(M, f - C @ v - K @ x - B * y**3)
        phi = state[4:].reshape(4, 4)
        tangent = K + 3 * y**2 * np.outer(B, B)
        dphi = np.linalg.solve(M, -tangent @ phi[:2] - C @ phi[2:])
        return np.r_[v, acceleration, phi[2:].ravel(), dphi.ravel()]

    sol = solve_ivp(rhs, [0, period], initial, method="DOP853", rtol=1e-11, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    end = sol.y[:, -1]
    multiplier = np.linalg.eigvals(end[4:].reshape(4, 4))
    return np.log(np.max(np.abs(multiplier))) / period, np.linalg.norm(end[:4] - initial[:4])


def checks(branch, drive=0.175, omega=2.22, derivatives="analytic"):
    """同频三解，逐支复核 / Same frequency, three independently corrected states."""
    w, q = branch[:2]
    rows = []
    p = oscillator(drive, derivatives=derivatives)
    for i in np.flatnonzero(np.diff(w > omega)):
        x = NewtonSolver(p, max_err=1e-12).solve_w_X(omega, X0=q[i])
        modes, _ = StabilitySolver(p).solve(p.scalar(omega), x)
        dq = SensitivitySolver(p).solve1(p.scalar(omega), x, "k")
        growth, closure = time_domain(x.numpy()[0], drive, omega)
        h = 1e-5
        nearby = [
            NewtonSolver(oscillator(drive, 1 + step, derivatives), max_err=1e-12).solve_w_X(
                omega, X0=x
            )
            for step in (-h, h)
        ]
        finite = (amplitude(nearby[1].numpy()[0]) - amplitude(nearby[0].numpy()[0])) / (2 * h)
        rows.append(
            dict(
                drive=drive,
                omega=omega,
                amplitude=amplitude(x.numpy()[0]),
                dA_dk=derivative(x.numpy()[0], dq.numpy()[0]),
                finite_difference=finite,
                hill=modes[:, 0].max(),
                floquet=growth,
                closure=closure,
            )
        )
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=result_dir(__file__))
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--derivatives", choices=("analytic", "ad"), default="analytic")
    args = parser.parse_args()
    branches = [trace(drive, derivatives=args.derivatives) for drive in DRIVES]
    folds = boundaries(branches[0], args.derivatives)
    verified = checks(branches[1], derivatives=args.derivatives)
    if len(verified) != 3 or not all(
        a["amplitude"] > b["amplitude"] for a, b in zip(verified, verified[1:])
    ):
        raise RuntimeError("Expected three distinct crossings")
    for row in verified:
        if (
            abs(row["hill"] - row["floquet"]) > 1e-6
            or row["closure"] > 1e-6
            or abs(row["dA_dk"] - row["finite_difference"]) > 1e-7
        ):
            raise RuntimeError("Independent verification failed")
        print(
            f"ω={row['omega']}  A={row['amplitude']:.7f}  σ={row['hill']:+.7f}  dA/dk={row['dA_dk']:+.7f}"
        )
    rows = []
    for drive, (w, q, growth, slope, _) in zip(DRIVES, branches):
        for i, a in enumerate(amplitude(q)):
            rows.append(
                dict(
                    drive=drive,
                    step=i,
                    omega=w[i],
                    amplitude=a,
                    growth=growth[i],
                    dA_dk=slope[i] if np.isfinite(slope[i]) else None,
                )
            )
    write_csv(args.output / "branches.csv", rows)
    write_csv(args.output / "folds.csv", folds)
    write_csv(args.output / "checks.csv", verified)
    curves = [(w, amplitude(q), growth, dk, changes) for w, q, growth, dk, changes in branches]
    Display.plot_branch_stability(
        curves, folds, verified, DRIVES, path=args.output / "figure.png", show=not args.no_show
    )


if __name__ == "__main__":
    main()
