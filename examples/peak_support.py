"""Petrov 低维振子共用的物理输入 / Oscillators and observables, 2004–2009."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.forces import Cubic, Friction
from nhp.harmonic import DynamicStiffness
from nhp.sensitivity import SensitivitySolver


class _LossBlocks(DynamicStiffness):
    """式 (22) 的阻尼块 hω(1.6/ω) = 1.6 h，其频率导数为零。"""

    def get_A(self, w):
        h = self._harmonic
        return self._assemble(self.K - self.M * (h * w) ** 2, 1.6 * h).unsqueeze(0)


class StructuralLoss(Model):
    """仅用于 GT2006-90147 的定频方程 / Phase-domain structural loss."""

    def harmonics(self, Nh):
        # C=0 since the extra frequency-independent block has zero derivative.
        return _LossBlocks(self, Nh)


def oscillator(fn, *, drive=100, loss=True, harmonics=10, samples=512, dc=0):
    model = StructuralLoss(K=40, C=0, M=1) if loss else Model(K=40, C=0.4, M=1)
    return HarmonicBalance(
        model, HarmonicLoad((0,), sine=drive, dc=dc), fn, HBConfig(harmonics, samples, "analytic")
    )


def damper(*, preload=300, kt=30, variation=0, phase=0, drive=100, loss=False):
    fn = Friction(
        (0,), kx=kt, ky=0, n0=preload, mu=0.3, a0=variation, integration="event", phase=phase
    )
    return oscillator(fn, loss=loss, drive=drive)


def waveform(problem, q, *, absolute=False):
    """细化时域峰相位 / Evaluate x using the refined phase of its maximum."""
    return float(SensitivitySolver(problem).sen1_cal(q, q, absolute=absolute)[0])


def frequency_sweep(start, stop, *, ds=0.035):
    """保留折返次序 / Continue in (q/25, ω/3)."""
    return FrequencySweep(
        start=start,
        stop=stop,
        endpoints=True,
        weight=1 / 25,
        weight_w=1 / 3,
        arc_len=ds,
        max_iter=30,
        max_step=26,
        min_step=1e-10,
        max_err=1e-10,
        newton_options=dict(max_iter=42, max_err=1e-11),
    )


def sweep(problem, start, stop, *, ds=0.035):
    for w, q, info in frequency_sweep(start, stop, ds=ds).steps(problem):
        yield float(w), q, info.residual_norm


def sharp_peak(problem, lo, hi, seed):
    """定参数细化时域峰 / Solve R=0 and x_ω(θ*)=0 on a regular branch."""
    newton = NewtonSolver(problem, max_iter=35, max_err=1e-11)
    sensitivity = SensitivitySolver(problem)

    def slope(w):
        q = newton.solve_w_X(w, X0=seed)
        dq = sensitivity.solve1(problem.scalar(w), q, "w")
        return float(sensitivity.sen1_cal(q, dq, absolute=False)[0])

    if slope(lo) < 0 or slope(hi) > 0:
        raise ValueError(f"Expected a maximum on [{lo}, {hi}]")
    w = brentq(slope, lo, hi, xtol=1e-11)
    q = newton.solve_w_X(w, X0=seed)
    return w, waveform(problem, q), q


def save(folder, name, rows):
    """写入全部实算点 / Write the actual points in branch order."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def figure(folder, name, fig):
    for ax in fig.axes:
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    fig.savefig(folder / f"{name}.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def cubic_orbit(problem, angle):
    """固定基频相位，穿过频率折点 / Solve R=0, a₁ sin φ + b₁ cos φ = 0."""
    c, s = np.cos(angle), np.sin(angle)
    amp = 31.25 * c
    z = np.zeros(problem.size + 1)
    z[2:4] = amp * np.array([-c, s])
    z[-1] = np.sqrt(40 + 0.75 * problem.fn.k * amp**2 - 1.6 * s / c)
    return phase_section(problem, angle, z)


def phase_section(problem, angle, seed):
    """相位截面 / Use a phase constraint when ω is ill-conditioned near a fold."""
    c, s = np.cos(angle), np.sin(angle)
    z = seed.copy()
    section = np.zeros_like(z)
    section[2:4] = [s, c]
    for _ in range(15):
        q = problem.coefficients(z[:-1])
        r, J = problem.equilibrium(q, problem.scalar(z[-1]), True, frequency=True)
        error = np.r_[r.numpy()[0], section @ z]
        matrix = np.vstack([J.numpy()[0], section])
        if np.linalg.norm(error) < 1e-8:
            # dR/dφ=0, d(a₁ sinφ+b₁ cosφ)/dφ=0.
            rhs = np.zeros_like(z)
            rhs[-1] = -c * z[2] + s * z[3]
            tangent = np.linalg.solve(matrix, rhs)
            dq = problem.coefficients(tangent[:-1])
            slope = SensitivitySolver(problem).sen1_cal(q, dq, absolute=False)[0]
            return z[-1], q, float(slope), np.linalg.norm(error)
        z -= np.linalg.solve(matrix, error)
    raise RuntimeError(f"Phase section failed at φ={angle}")


def cubic_peak(k, harmonics=10):
    """式 (22) 的立方振子 / Locate a stationary signed amplitude in the phase chart."""
    problem = oscillator(Cubic((0,), k), drive=50, harmonics=harmonics)
    angle = brentq(lambda phi: cubic_orbit(problem, phi)[2], -0.1, 0.1, xtol=1e-13)
    omega, q, _, residual = cubic_orbit(problem, angle)
    return problem, omega, q, residual


def peak_sensitivity(problem, w, q, name, *, harmonic=None):
    """峰轨迹导数 / dω*/dp = −γ_{ωp}/γ_{ωω}; γ*' = γ_p when γ_ω = 0."""
    solver = SensitivitySolver(problem)
    w = problem.scalar(w)
    qw, qww = solver.solve2(w, q, ("w", "w"))
    qp, qwp = solver.solve2(w, q, (name, "w"))
    if harmonic is None:
        # γ=max x. The phase of the displacement peak moves when ω and p vary.
        gp = solver.sen1_cal(q, qp, absolute=False)[0]
        gw = solver.sen1_cal(q, qw, absolute=False)[0]
        gww = solver.sen2_cal(q, qw, qww, absolute=False)[0]
        gwp = solver.sen2_cal(q, qw, qwp, dXdp2=qp, absolute=False)[0]
    else:
        # γ=A_h. At γ_ω=0, (A_h²/2)_{ωp}=A_h γ_{ωp}.
        slots = problem.harmonic_slice(0, harmonic)
        y, yw, yp, yww, ywp = (v[0, slots] for v in (q, qw, qp, qww, qwp))
        gp, gw = y @ yp / y.norm(), y @ yw / y.norm()
        gww = (yw @ yw + y @ yww) / y.norm()
        gwp = (yp @ yw + y @ ywp) / y.norm()
    if gww >= 0:
        raise ValueError("A negative curvature is required for a regular peak.")
    return dict(
        domega_dp=float(-gwp / gww), dpeak_dp=float(gp), slope=float(gw), curvature=float(gww)
    )
