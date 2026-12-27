"""非稳态扫频 / Newmark dynamics for alternating blades, allowing a common response."""

from math import pi, sqrt

import numpy as np

from nhp.forces import asperity_force
from papers.disk import ALPHA, BETA, modes

PAPER = "2003_time_domain_friction"


def pair(count):
    """EO4 forces alternate. Unilateral contact also excites the common (ND0) sector."""
    if not 1 <= count <= 48:
        raise ValueError("Require 1 to 48 modes per sector")
    common, wave = modes(0), modes(4)
    even, odd = (m.shapes[:2, :count] for m in (common, wave))
    jump = np.block([[even, odd], [even, -odd]]) / sqrt(2)
    load = np.r_[np.zeros(count), sqrt(2) * wave.shapes[2, :count]]
    lam = np.r_[common.values[:count], wave.values[:count]]
    return lam, jump, load


def reaction(u, old, shear, preload, mu):
    """相邻两接头的 Jenkins 极限 / Normal reactions are relative to the preload."""
    normal = np.maximum(preload + 0.22 * u[1::2], 0)
    trial = shear + 0.10 * (u[::2] - old[::2])
    f = np.empty(4)
    f[::2] = np.clip(trial, -mu * normal, mu * normal)
    f[1::2] = normal - preload
    return f


def sweep(system, steps, preload, mu, duration=0.025):
    """β=1/4, γ=1/2. Eliminate modal unknowns before correcting the four joint forces."""
    lam, jump, load = system
    t = np.linspace(0, duration, steps + 1)
    dt = t[1]
    drive = np.sin(2 * pi * (2500 * t + 250 * t**2 / duration))
    damping = ALPHA + BETA * lam
    inv = 1 / (1 + dt * damping / 2 + dt**2 * lam / 4)
    correction = 1e6 * inv[:, None] * jump.T
    compliance = dt**2 / 4 * jump @ correction
    q = v = acc = np.zeros_like(lam)
    u = np.zeros((len(t), 4))
    f = np.zeros_like(u)
    supplied = dissipated = defect = 0.0
    for i in range(1, len(t)):
        qp = q + dt * v + dt**2 / 4 * acc
        vp = v + dt / 2 * acc
        free = inv * (1e6 * load * drive[i] - lam * qp - damping * vp)
        trial = jump @ (qp + dt**2 / 4 * free)
        force = f[i - 1]
        for _ in range(12):
            candidate = reaction(trial - compliance @ force, u[i - 1], f[i - 1, ::2], preload, mu)
            error = np.max(abs(candidate - force))
            force = candidate
            if error < 1e-11:
                break
        else:
            raise ArithmeticError(f"Refine the time step at t={t[i]:g} s, force update {error:g} N")
        defect = max(defect, error)
        f[i] = force
        acc = free - correction @ force
        previous = v
        q, v = qp + dt**2 / 4 * acc, vp + dt / 2 * acc
        u[i] = jump @ q
        middle = (v + previous) / 2
        supplied += dt * (drive[i] + drive[i - 1]) / 2 * (load @ middle)
        dissipated += dt * 1e-6 * (damping * middle @ middle)
    # Discrete energy balance for the two-sector cell. Joint work includes stored energy.
    joint = np.sum((f[1:] + f[:-1]) / 2 * np.diff(u, axis=0))
    stored = 0.5e-6 * (v @ v + lam * q @ q)
    imbalance = abs(supplied - dissipated - joint - stored)
    metrics = dict(
        preload_N=preload,
        mu=mu,
        steps=steps,
        max_jump_um=np.max(abs(u[:, 0])),
        open_fraction=np.mean(f[:, 1] == -preload),
        input_uJ=supplied,
        damping_uJ=dissipated,
        joint_uJ=joint,
        mechanical_uJ=stored,
        balance_uJ=imbalance,
        last_update_N=defect,
    )
    if not imbalance < 1e-7 * max(1, abs(supplied)):
        raise ArithmeticError(f"Discrete work imbalance {imbalance} µJ")
    return t, u[:, 0], u[:, 1], f[:, 0], f[:, 1] + preload, metrics


def main():
    from papers.output import COLORS, plot, save, table

    fig, axes = plot(2, 2)
    rows, checks = [], []
    for (p, mu), color in zip(((0.5, 0), (0.5, 0.3), (0.05, 0.3)), COLORS):
        for count, steps in ((12, 10000), (24, 5000), (24, 10000)):
            t, x, y, shear, normal, check = sweep(pair(count), steps, p, mu)
            # Replay the computed path with the finite-c asperity law, without feedback.
            smooth = asperity_force(t, x[:, None], normal, 0.10, mu, c=1.0)[:, 0]
            check.update(modes_per_sector=count, replay_difference_N=np.max(abs(smooth - shear)))
            checks.append(check)
            print(check, flush=True)
        label = f"P = {p:g} N, μ = {mu:g}"
        axes[0, 0].plot(t * 1000, x, color=color, label=label, lw=0.9)
        axes[0, 1].plot(t * 1000, y, color=color, lw=0.9)
        zoom = (t >= 0.014) & (t <= 0.016)
        axes[1, 0].plot(t[zoom] * 1000, shear[zoom], color=color, lw=1.2)
        axes[1, 1].plot(x[zoom], shear[zoom], color=color, lw=1.2)
        fields = ("time_s", "axial_um", "compression_um", "shear_N", "normal_N", "replay_N")
        for values in zip(t, x, y, shear, normal, smooth):
            rows.append(dict(zip(fields, values), preload_N=p, mu=mu))
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].set(title="Chirp   /   2500–3000 Hz", xlabel="Time (ms)", ylabel="Axial jump (µm)")
    axes[0, 1].set(title="First joint", xlabel="Time (ms)", ylabel="Compression (µm)")
    axes[1, 0].set(title="Near resonance", xlabel="Time (ms)", ylabel="Shear (N)")
    axes[1, 1].set(
        title="Transient path   /   14–16 ms", xlabel="Axial jump (µm)", ylabel="Shear (N)"
    )
    table(PAPER, "transient", rows)
    table(PAPER, "refinement", checks)
    save(PAPER, "transient", fig)


if __name__ == "__main__":
    main()
