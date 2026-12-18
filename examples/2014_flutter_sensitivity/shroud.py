"""GT2014-26673 方向扩展 / Self-excited EO4 shroud motion in one open H8 mode.

M ẍ − 2γMω₀ ẋ + Kx + T = 0, γ = ζ_a − ζ_s > 0, |T| ≤ μp.
x is the axial joint jump in µm. There is no external load or normal motion.
The imposed negative damping has no aerodynamic or centrifugal calibration.
The single-harmonic balance and the independent stick-slip return map below
apply to this modal oscillator only. Neither reproduces a measured flutter limit.
"""

from math import acos, cos, pi, sin, sqrt, tau

import numpy as np
from scipy.optimize import brentq

from examples.shroud.stability import FT, KT, MT, MU, ZETA
from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare

PAPER = "2014_flutter_sensitivity"
K = MT * (tau * FT) ** 2  # N/µm, from the first mass-normalized axial port.
PRELOAD = 0.5
NODES, WEIGHTS = np.polynomial.legendre.leggauss(18)


def storage(r):
    """余弦投影 / T₁c = kt A H(r), r = μp/(kt A), with x = A cos θ."""
    if r >= 1:
        return 1.0, 0.0
    theta = acos(1 - 2 * r)
    return (theta - sin(theta) * cos(theta)) / pi, 4 * sin(theta) / pi


def work(a, gamma, p=PRELOAD, kt=KT, mu=MU):
    """每周期供能与滞回面积 / µJ per joint, including sticking below the slip amplitude."""
    if not (a >= 0 and p > 0 and kt > 0 and mu > 0):
        raise ValueError("expected nonnegative amplitude and positive contact parameters")
    if a == 0:
        return 0.0, 0.0
    limit = mu * p
    ratio = sqrt(1 + kt * storage(limit / (kt * a))[0] / K)
    return tau * gamma * K * ratio * a * a, 4 * limit * max(a - limit / kt, 0.0)


def threshold(kt=KT):
    """Maximize γ(r)=2 kt r(1−r)/(π K ν) where ν = ω/ω₀."""

    def derivative(r):
        h, dh = storage(r)
        return 1 - 2 * r - r * (1 - r) * kt * dh / (2 * (K + kt * h))

    r = brentq(derivative, 0, 1)
    nu = sqrt(1 + kt * storage(r)[0] / K)
    return r, 2 * kt * r * (1 - r) / (pi * K * nu)


def balance(branch, gamma, p=PRELOAD, kt=KT, mu=MU):
    """净功 G=A²g(r)=0 / Fix phase by a positive first cosine and zero sine.

    g = 2πγ K ν − 4 kt r(1−r). At a root, dG/dA = −Ar g_r.
    Branch derivatives follow from r_b = −g_b/g_r at fixed remaining inputs.
    """
    if branch not in ("small", "large") or not (kt > 0 and p > 0 and mu > 0):
        raise ValueError("choose small or large with positive contact parameters")
    critical, maximum = threshold(kt)
    if not 0 < gamma < maximum:
        raise ValueError("two simple cycles require 0 < gamma < the HB1 fold")

    def g(r):
        return tau * gamma * K * sqrt(1 + kt * storage(r)[0] / K) - 4 * kt * r * (1 - r)

    bracket = (critical, 1) if branch == "small" else (0, critical)
    r = brentq(g, *bracket, xtol=1e-14)
    a = mu * p / (kt * r)
    h, dh = storage(r)
    nu = sqrt(1 + kt * h / K)
    slope = kt * dh / (2 * K * nu)
    gr = tau * gamma * K * slope - 4 * kt * (1 - 2 * r)
    derivatives = {}
    for key, partial in (
        ("gamma", tau * K * nu),
        ("p", 0.0),
        ("mu", 0.0),
        ("kt", pi * gamma * h / nu - 4 * r * (1 - r)),
    ):
        dr = -partial / gr
        da = a * ((key == "p") / p + (key == "mu") / mu - (key == "kt") / kt - dr / r)
        df = FT * (slope * dr + (key == "kt") * h / (2 * K * nu))
        derivatives[key] = np.array([da, df])
    return np.array([a, FT * nu]), -a * r * gr, derivatives


def _half(a, gamma, k):
    """正峰至负峰 / Half-return in units of μp/kt and ω₀ t, with k=kt/K.

    At the positive maximum T=μp, the slider sticks until x=a−2.
    During slip T=−μp. Both stages have the exact affine oscillator solution.
    """

    def flow(t, x, v, stiffness, load):
        w = sqrt(stiffness - gamma**2)
        c, s = np.cos(w * t), np.sin(w * t) / w
        steady = load / stiffness
        y = x - steady
        e = np.exp(gamma * t)
        return steady + e * ((c - gamma * s) * y + s * v), e * (
            (c + gamma * s) * v - stiffness * s * y
        )

    def stick(t):
        return flow(t, a, 0, 1 + k, k * (a - 1))

    ts = brentq(lambda t: stick(t)[0] - a + 2, 0, pi / sqrt(1 + k - gamma**2), xtol=1e-14)
    entry = stick(ts)

    def slip(t):
        return flow(t, *entry, 1, k)

    tf = brentq(lambda t: slip(t)[1], 0, pi / sqrt(1 - gamma**2), xtol=1e-14)
    return -slip(tf)[0], ((ts, stick), (tf, slip))


def shooting(branch, gamma, p=PRELOAD, kt=KT, mu=MU):
    """独立周期打靶 / Match peak magnitude and recover the actual first harmonic.

    For this sweep, twice the slip amplitude lies between the two roots.
    The return multiplier measures amplitude perturbations on the peak section.
    """
    if branch not in ("small", "large") or not (p > 0 and 0 < gamma < 1 and kt > 0 and mu > 0):
        raise ValueError("invalid stick-slip return parameters")

    def advance(a):
        return _half(a, gamma, kt / K)[0]

    a = brentq(
        lambda x: advance(x) - x, *((1.0, 2.0) if branch == "small" else (2.0, 64.0)), xtol=1e-13
    )
    end, stages = _half(a, gamma, kt / K)
    duration = sum(dt for dt, _ in stages)
    scale = mu * p / kt
    first, energy, start = 0j, 0.0, 0.0
    for dt, state in stages:
        t = dt * (NODES + 1) / 2
        x, v = state(t)
        first += dt / duration * (WEIGHTS @ (x * np.exp(-1j * pi * (start + t) / duration)))
        energy += dt / 2 * (WEIGHTS @ (v * v))
        start += dt
    supply = 4 * gamma * K * scale**2 * energy
    loss = 4 * mu * p * scale * (a - 1)
    eps = 1e-5 * a
    multiplier = ((advance(a + eps) - advance(a - eps)) / (2 * eps)) ** 2
    return dict(
        time_first_um=scale * abs(first),
        time_peak_um=scale * a,
        time_Hz=FT * pi / duration,
        multiplier=multiplier,
        closure_um=scale * abs(end - a),
        time_work_defect_uJ=abs(supply - loss),
    )


def study():
    """Validate projection, energy closure, return-map stability and branch derivatives."""
    rows, checks = [], []
    law = Friction((0,), KT, 0, PRELOAD, MU, a0=0, integration="event")
    for branch in ("small", "large"):
        for gamma in np.linspace(0.004, 0.019, 31):
            inputs = dict(gamma=gamma, p=PRELOAD, kt=KT, mu=MU)
            (a, hz), slope, derivatives = balance(branch, **inputs)
            supplied, lost = work(a, gamma)
            # 同一摩擦力元的事件积分 / Verify both HB1 coefficients using nhp.
            q = np.array([0, 0, a, 0]).reshape(2, 2, 1)
            tc, ts = prepare(law, q, 128).force[1, :, 0]
            residual = max(abs((K - MT * (tau * hz) ** 2) * a + tc), abs(ts + supplied / (pi * a)))
            direct = shooting(branch, **inputs)
            if (slope < 0) != (direct["multiplier"] < 1):
                raise ArithmeticError("slow-flow and time-domain stability disagree")
            rows.append(
                dict(
                    branch=branch,
                    gamma=gamma,
                    imposed_ratio=gamma + ZETA,
                    p_N=PRELOAD,
                    mu=MU,
                    kt_N_per_um=KT,
                    first_um=a,
                    Hz=hz,
                    supply_uJ=supplied,
                    loss_uJ=lost,
                    net_slope_N=slope,
                    stable=slope < 0,
                    event_defect_N=residual,
                    **direct,
                )
            )
            for key, (da, df) in derivatives.items():
                step = inputs[key] * 1e-5
                plus, minus = [
                    balance(branch, **(inputs | {key: inputs[key] + s * step}))[0] for s in (1, -1)
                ]
                fa, ff = (plus - minus) / (2 * step)
                checks.append(
                    dict(
                        branch=branch,
                        gamma=gamma,
                        parameter=key,
                        step=step,
                        dA_um=da,
                        df_Hz=df,
                        fd_dA_um=fa,
                        fd_df_Hz=ff,
                    )
                )
    return rows, checks


def main():
    from examples.shroud.output import COLORS, plot, save, table

    rows, checks = study()
    energy = []
    for a in np.linspace(0, 12, 241):
        supplied, lost = work(a, 0.01)
        energy.append(dict(first_um=a, supply_uJ=supplied, loss_uJ=lost, net_uJ=supplied - lost))
    table(PAPER, "work", energy)
    table(PAPER, "flutter", rows)
    table(PAPER, "sensitivity", checks)
    fig, (power, cycles, deriv) = plot(cols=3, width=14)
    fig.suptitle(
        "EO4   /   Autonomous single-mode oscillator   ·   Prescribed negative damping, 0.5 N preload"
    )
    power.plot([r["first_um"] for r in energy], [r["supply_uJ"] for r in energy], label="Supply")
    power.plot(
        [r["first_um"] for r in energy], [r["loss_uJ"] for r in energy], label="Friction loss"
    )
    for branch, style, color in (("small", "Stable", COLORS[2]), ("large", "Unstable", COLORS[1])):
        points = [r for r in rows if r["branch"] == branch]
        nominal = min(points, key=lambda r: abs(r["gamma"] - 0.01))
        power.scatter(nominal["first_um"], nominal["loss_uJ"], color=color, s=42, zorder=5)
        x = [100 * r["gamma"] for r in points]
        cycles.plot(x, [r["first_um"] for r in points], color=color, label=style + " HB1")
        cycles.plot(
            x[::3],
            [r["time_first_um"] for r in points[::3]],
            "o",
            color=color,
            mfc="none",
            label="Time shooting" if branch == "small" else None,
        )
        selected = [r for r in checks if r["branch"] == branch and r["parameter"] == "gamma"]
        deriv.plot(x, [r["df_Hz"] / 100 for r in selected], color=color, label=style)
        deriv.plot(
            x[::3],
            [r["fd_df_Hz"] / 100 for r in selected[::3]],
            "o",
            mfc="none",
            color=color,
            label="Central differences" if branch == "small" else None,
        )
    power.set(
        title="Net negative damping ratio 1%",
        xlabel="Joint amplitude (µm)",
        ylabel="Work per cycle (µJ)",
    )
    cycles.set(title="Limit cycles", yscale="log", ylabel="First harmonic (µm)")
    cycles.minorticks_off()
    ticks = [2, 3, 5, 10, 20, 30]
    cycles.set_yticks(ticks, ticks)
    deriv.set(title="HB1 frequency sensitivity", ylabel="Hz per percentage point")
    for ax in (cycles, deriv):
        ax.set_xlabel("Net negative damping ratio (%)")
    for ax in (power, deriv):
        ax.legend(frameon=False, fontsize=8)
    cycles.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0, 0.32))
    save(PAPER, "flutter", fig)


if __name__ == "__main__":
    main()
