"""扰动能量收支 / Directional energy balance along the piecewise-smooth EO4 orbit."""

import argparse
from dataclasses import dataclass
from math import tau

import numpy as np
from scipy.integrate import solve_ivp

from nhp.analysis.jenkins_cycle import SwitchError

from . import jenkins_impulse as impulse


@dataclass(frozen=True)
class Budget:
    """Changes in twice the incremental energy for a unit velocity input."""

    damping: float
    rotation: float
    feedback: float
    radial_loss: float
    radial_gain: float
    change: float
    residual: float
    worst_arc: float
    entries: int


def balance(launch, phase, velocity, *, rtol=1e-10, steps=64, on_entry=None):
    """Integrate each work term separately for one real or complex kick.

    If given, on_entry(arc, radial, limit, jump) observes the incoming
    traction variation, radius variation and net energy change.
    """
    s, v = launch.system, launch.block
    n, d = v.n, v.size
    velocity = np.asarray(velocity)
    if velocity.shape != (n,) or not np.isclose(np.linalg.norm(velocity), 1, rtol=1e-9, atol=0):
        raise ValueError("Expected a unit velocity input")
    if not 1e-13 <= rtol <= 1e-6 or type(steps) is not int or steps < 8:
        raise ValueError("Invalid integration controls")
    launch._arc(phase)
    weight = launch.model.weights(launch.hz, 2) / v.law.kt
    damping = -v.linear.diagonal()[n : 2 * n].real
    # z=(δx,δv,δc), followed by three continuous and two discrete work terms.
    z = np.zeros(d + 5, dtype=np.result_type(v.linear, velocity))
    z[n : 2 * n] = velocity

    def energy():
        return np.linalg.norm(launch.upper @ z[:d]) ** 2

    def rates(t, state):
        x, speed, offset = np.split(state[:d], (n, 2 * n))
        out = np.zeros_like(state)
        out[:d] = v.linear @ state[:d]
        out[d] = -2 * (damping @ abs(speed) ** 2)
        active = arc.active
        if not len(active):
            return out
        nominal = arc.state(t)
        base_speed = nominal[s.n : 2 * s.n]
        traction = s.trial(nominal)[1][active]
        radius = np.linalg.norm(traction, axis=1)
        u = traction / radius[:, None]
        p = u[:, ::-1] * [-1, 1]
        slip = s.elastic[active] @ base_speed
        lam = (u * slip).sum(axis=1) - s.limit[active] @ base_speed
        v.slide(out[:d, None], state[:d, None], active, radius, u, slip, lam)
        shear = v.elastic[active] @ x + offset.reshape(-1, 2)[active]
        angle = (p * shear).sum(axis=1) / radius
        limit = v.limit[active] @ x
        load = (u * (v.elastic[active] @ speed)).sum(axis=1) - v.limit[active] @ speed
        load += (p * slip).sum(axis=1) * angle
        out[d + 1] = -2 * (weight[active] @ (lam * radius * abs(angle) ** 2))
        out[d + 2] = -2 * (weight[active] @ (limit.conj() * load).real)
        return out

    entries = 0
    worst = 0.0
    for start, end in [(phase, tau), (0.0, phase)]:
        for arc in launch.paths:
            a, b = max(arc.start, start), min(arc.stop, end)
            if a >= b:
                continue
            old = energy()
            work = z[d:].sum().real
            ivp = solve_ivp(
                rates,
                (a, b),
                z,
                method="DOP853",
                max_step=tau / steps,
                rtol=rtol,
                atol=0.02 * rtol,
                t_eval=[b],
            )
            if not ivp.success:
                raise SwitchError(ivp.message)
            z = ivp.y[:, -1].copy()
            worst = max(worst, abs(energy() - old - (z[d:].sum().real - work)))
            if b == arc.stop and arc.entry:
                j, u = arc.entry
                old = energy()
                traction = v.elastic[j] @ z[:n] + z[2 * n : d].reshape(-1, 2)[j]
                radial, limit = u @ traction, v.limit[j] @ z[:n]
                loss = -weight[j] * abs(radial) ** 2
                gain = weight[j] * abs(limit) ** 2
                if on_entry is not None:
                    on_entry(arc, radial, limit, loss + gain)
                z[d + 3] += loss
                z[d + 4] += gain
                v.entry(z[:d, None], j, u)
                worst = max(worst, abs(energy() - old - loss - gain))
                entries += 1
    change = energy() - 1
    terms = z[d:].real
    residual = change - terms.sum()
    if not max(abs(residual), worst) <= max(1e-9, 100 * rtol):
        raise SwitchError("Incremental energy balance failed")
    return Budget(*terms, change, residual, worst, entries)


def study(model, samples, *, r=0, rtol=1e-10, steps=64):
    base, ring = impulse.base, impulse.ring
    system, shot, _ = base.solve(model.nominal)
    paths = ring.arcs(system, shot)
    a = impulse.Impulse(model, system, paths, base.HZ, r)
    frozen = impulse.Impulse(model, system, paths, base.HZ, r, frozen=True)
    grid = a.sweep(samples)
    peak = a.refine(grid) if r == 0 else max(grid[: samples // 2], key=lambda p: p.gain)
    t = peak.phase
    print(f"m={a.n // 2} {r}/{r + 4} phase={t:.10f} gain={peak.gain:.10f}")
    for label, entry, theta, velocity in [
        ("peak", a, t, peak.velocity),
        ("frozen", frozen, t, peak.velocity),
        ("zero", a, 0.0, peak.velocity),
        ("zero_opt", a, 0.0, grid[0].velocity),
    ]:
        budget = balance(entry, theta, velocity, rtol=rtol, steps=steps)
        if label == "peak" and abs(budget.change - (peak.gain**2 - 1)) > 1e-7:
            raise SwitchError("Inconsistent peak gain")
        if label == "frozen" and budget.change > 1e-9:
            raise SwitchError("Frozen-pressure energy grew")
        print(label, " ".join(f"{k}={v:.10g}" for k, v in vars(budget).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, nargs="+", default=[6])
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--divisions", type=int, default=0)
    parser.add_argument("--order", type=int, choices=range(4), default=0)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    model = impulse.ring.modes(max(args.count), args.divisions)
    for count in args.count:
        study(model.truncate(count), args.samples, r=args.order, rtol=args.rtol, steps=args.steps)


if __name__ == "__main__":
    main()
