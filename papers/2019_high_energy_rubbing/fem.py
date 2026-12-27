"""高能碰摩的等温类比 / Axial moving belt on each shroud, EO4 and prescribed normal force."""

from dataclasses import dataclass
from functools import lru_cache
from math import pi, tau

import numpy as np
from scipy.optimize import root
from scipy.sparse.linalg import splu

from nhp.forces import drifting_slider
from papers.disk import ALPHA, BETA, geometry

PAPER = "2019_high_energy_rubbing"
KT, MU = 0.10, 0.30  # N/µm, dimensionless


@lru_cache(maxsize=2)
def sector(odd):
    x, _, _, fe, t0, t1, crown, weights = geometry()
    t = t0 - t1 if odd else t0 + t1
    m, k = (t.T @ a @ t for a in (fe.M, fe.K))
    load = np.zeros_like(x)
    for side in crown:
        load[side, 2] = weights / 2
    return m, k, ALPHA * m + BETA * k, t.T @ load.ravel()


@dataclass
class Port:
    hz: float
    flexibility: np.ndarray
    damping: np.ndarray
    residual: np.ndarray


def transfer(hz, order):
    """Unit axial load per harmonic. Both DC and even harmonics use nodal diameter zero."""
    flexibility, damping, residual = [], [], []
    for h in range(order + 1):
        m, k, c, b = sector(h % 2)
        w = tau * hz * h
        z = k - w * w * m + 1j * w * c
        u = splu(z.tocsc()).solve(b)
        flexibility.append(1e6 * (b @ u))  # µm/N
        damping.append(1e6 * pi * h * w * np.vdot(u, c @ u).real)
        residual.append(np.linalg.norm(z @ u - b))
    return Port(hz, np.array(flexibility), np.array(damping), np.array(residual))


def slip_heat(q, drift, limit, samples=4096):
    """Replay in time. Plastic slip Δs = Δy − ΔT/k, heat = μN Σ|Δs| in µJ."""
    theta = np.linspace(0, tau, samples + 1)
    y = np.real(np.exp(1j * np.outer(theta, np.arange(len(q)))) @ q) + drift * theta
    dy = np.diff(y)
    shear = np.copysign(limit, drift)
    for _ in range(2):
        initial, slip = shear, 0.0
        for dx in dy:
            trial = shear + KT * dx
            shear = min(limit, max(-limit, trial))
            slip += abs(trial - shear) / KT
    if abs(shear - initial) > 1e-9:
        raise ArithmeticError("aperiodic slider force")
    return limit * slip


def solve(port, speed, normal, order=None):
    """Prescribed positive speed means relative displacement y = q + vt. SI speed."""
    nh = len(port.flexibility) if order is None else order + 1
    if not 2 <= nh <= len(port.flexibility):
        raise ValueError("Use at least one harmonic and build enough FE blocks")
    g = port.flexibility[:nh]
    mapping = np.zeros((2 * nh, 2 * nh))
    for h, z in enumerate(g):
        j = 2 * h
        mapping[j : j + 2, j : j + 2] = [[z.real, z.imag], [-z.imag, z.real]]
    drive = np.zeros(2 * nh)
    drive[2] = 1.0
    drift = 1e6 * speed / (tau * port.hz)
    keep = np.r_[0, 2 : 2 * nh]
    q = np.zeros_like(drive)

    def equilibrium(x):
        q[keep] = x
        force, tangent = drifting_slider(q, drift, KT, MU * normal)
        r = q - mapping @ (drive - force)
        jac = np.eye(q.size) + mapping @ tangent
        return r[keep], jac[np.ix_(keep, keep)]

    seed = mapping @ drive
    x = root(equilibrium, seed[keep], jac=True, tol=1e-10).x
    error = np.max(abs(equilibrium(x)[0]))
    force, _ = drifting_slider(q, drift, KT, MU * normal)
    fh = force[::2] - 1j * force[1::2]
    qh = q[::2] - 1j * q[1::2]
    # Mechanical input = damping + ∮ T dq. Sliding heat additionally includes 2π T₀ v/ω.
    work = pi * np.sum(np.arange(nh) * (fh * qh.conj()).imag)
    belt = tau * drift * force[0]
    heat = work + belt
    replay = slip_heat(qh, drift, MU * normal)
    if not abs(replay - heat) < 1e-3:
        raise ArithmeticError(f"check slip integration: {heat=} vs {replay=} µJ")
    net = drive[::2] - fh
    damping = port.damping[:nh] @ abs(net) ** 2
    balance = abs(pi * q[3] - damping - work)
    residual = max(port.residual[:nh] * abs(net))
    if not (error < 1e-8 and balance < 1e-7 and residual < 1e-7 and heat > -1e-8):
        raise ArithmeticError((port.hz, speed, normal, error, balance, residual, heat))
    return dict(
        frequency_Hz=port.hz,
        speed_m_s=speed,
        normal_N=normal,
        H=nh - 1,
        axial_um=abs(qh[1]),
        mean_um=q[0],
        mean_shear_N=force[0],
        input_uJ=pi * q[3],
        slip_heat_uJ=replay,
        dynamic_work_uJ=work,
        belt_work_uJ=belt,
        heat_W=heat * port.hz * 1e-6,
        damping_uJ=damping,
        energy_error_uJ=balance,
        port_error_um=error,
        fe_error_N=residual,
    )


def main():
    from papers.output import plot, save, table

    levels = (0.4, 1.0, 4.0)
    speeds = (0.0, 0.1, 0.5, 2.0)
    rows = []
    for hz in np.arange(2640, 2761, 3):
        port = transfer(hz, 5)
        for normal in levels:
            for speed in speeds:
                rows.append(solve(port, speed, normal))
    port = transfer(2697, 11)
    checks = [solve(port, v, 1.0, h) for v in speeds for h in (1, 3, 5, 7, 9, 11)]
    table(PAPER, "rubbing", rows)
    table(PAPER, "harmonics", checks)
    fig, axes = plot(2, 2)
    for ax, normal in zip(axes.flat, levels):
        for speed in speeds:
            curve = [r for r in rows if r["normal_N"] == normal and r["speed_m_s"] == speed]
            ax.plot(
                [r["frequency_Hz"] for r in curve],
                [r["axial_um"] for r in curve],
                label=f"{speed:g} m/s",
            )
        ax.set(
            title=f"Normal load   /   {normal:g} N",
            xlabel="Frequency (Hz)",
            ylabel="Axial fundamental (µm)",
        )
        ax.legend()
    ax = axes[1, 1]
    for speed in speeds:
        curve = [r for r in rows if r["normal_N"] == 1 and r["speed_m_s"] == speed]
        ax.plot(
            [r["frequency_Hz"] for r in curve], [r["heat_W"] for r in curve], label=f"{speed:g} m/s"
        )
    ax.set(title="Heat including belt work   /   1 N", xlabel="Frequency (Hz)", ylabel="Power (W)")
    ax.legend()
    save(PAPER, "rubbing", fig)
    print(
        len(rows),
        "fixed-frequency solves, max balance error (µJ)",
        max(r["energy_error_uJ"] for r in rows),
    )


if __name__ == "__main__":
    main()
