"""先找法向周期轨道 / Independent normal shooting for Petrov's balanced case."""

from dataclasses import dataclass
from math import pi, tau

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from demo.contact_boundary import cycle, diagnostics


@dataclass(frozen=True)
class Seed:
    angle: float  # contact angle, rad
    growth: float  # normal exponent of the piecewise-linear flow
    q: np.ndarray  # Fourier guess for both axes


def closure(alpha, omega, n0, ky):
    """固定接触角，消去速度与激励相位 / Return sin²φ + cos²φ − 1, φ and v."""

    def residual(phase, speed=0):
        return cycle([omega, phase, speed, alpha], n0, ky)[0]

    # 利用仿射性恢复三列。Scale the speed unknown to v / 100.
    r0 = residual(0)
    offset = (r0 + residual(pi)) / 2
    matrix = np.column_stack((residual(0, 100) - r0, residual(pi / 2) - offset, r0 - offset))
    v, s, c = np.linalg.solve(matrix, -offset)
    return s**2 + c**2 - 1, np.arctan2(s, c) % tau, 100 * v


def _coefficients(orbit, n0, ky, harmonics):
    """只用于初值 / Project the two normal segments on the absolute forcing phase."""
    _, phase, _, angle = orbit
    segments = cycle(orbit, n0, ky, samples=513)
    h = np.arange(harmonics + 1)
    y = np.zeros(len(h), dtype=complex)
    for states, left, right in zip(segments, [0, angle], [angle, tau]):
        theta = phase + np.linspace(left, right, len(states))
        wave = states[:, 0] - n0 / ky  # z = y + N₀ / k_y
        y += trapezoid(np.exp(-1j * np.outer(h, theta)) * wave, theta, axis=1) / pi
    y[0] /= 2
    return y


def discover(omega, *, n0=300, ky=40, harmonics=10, cells=720):
    """在一次分离假设下找变号根，另检验全接触 / No HB curve is used here."""
    if not all(0 < x < np.inf for x in (omega, n0, ky)) or harmonics < 1 or cells < 2:
        raise ValueError("require positive ω, preload, stiffness and order, and at least two cells")

    def scalar(alpha):
        return closure(alpha, omega, n0, ky)[0]

    # α=0, 2π 是退化事件。Exclude both endpoints from the shooting equations.
    grid = np.linspace(1e-6, tau - 1e-6, cells + 1)
    values = np.array([scalar(a) for a in grid])
    candidates = []

    def add(angle, growth, y):
        z = np.zeros((harmonics + 1, 2), dtype=complex)
        z[1, 0] = -100j / (40 - omega**2 + 0.4j * omega)  # free tangential seed
        z[:, 1] = y
        candidates.append(Seed(angle, growth, np.stack((z.real, -z.imag), axis=1).ravel()))

    # 全接触只约束法向，切向仍可能滑移。The slider is corrected by HB.
    y = np.zeros(harmonics + 1, dtype=complex)
    y[1] = -100j / (80 + ky - omega**2 + 0.4j * omega)
    if abs(y[1]) <= n0 / ky:
        add(tau, -0.4 / 2, y)  # σ = −Cyy / (2 Myy)

    roots = list(grid[values == 0])
    for i in np.flatnonzero(values[1:] * values[:-1] < 0):
        roots.append(brentq(scalar, grid[i], grid[i + 1]))
    for alpha in sorted(roots, reverse=True):
        _, phase, speed = closure(alpha, omega, n0, ky)
        orbit = [omega, phase, speed, alpha]
        defect = np.linalg.norm(cycle(orbit, n0, ky)[0], np.inf)
        if defect > 1e-8:
            raise RuntimeError(f"shooting did not close at α={alpha:g}")
        # 逐段检查接触侧、进出方向与多余过零。Check both event directions.
        row = diagnostics(orbit, n0, ky, defect)
        add(alpha, row["growth"], _coefficients(orbit, n0, ky, harmonics))

    return grid, values, candidates
