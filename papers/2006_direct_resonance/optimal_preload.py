"""GT2006-90147 Fig. 1. Local constant-load optimum from a two-arc orbit.

Independent of the Fourier solver. The assumed orbit has half-period antisymmetry,
one displacement maximum and one minimum per cycle, stick followed by saturated
sliding between successive extrema. Frequencies are in rad/s and derivatives use
the dimensionless phase. The structural loss is specific to this benchmark.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import root

K, KT, MU, LOSS, LOAD = 40.0, 30.0, 0.30, 1.6, 100.0
PAPER = 475.3
NODES, WEIGHTS = np.polynomial.legendre.leggauss(24)


def single_harmonic():
    """The exact optimum within the H=1 approximation. Not an exact time solution."""
    amplitude = LOAD / (LOSS + KT / np.pi)
    return dict(preload=KT * amplitude / (2 * MU), omega=np.sqrt(K + KT / 2), amplitude=amplitude)


def advance(initial, phase, span, w, stiffness, bias):
    """Exact solution of w²x'' + LOSS x' + stiffness x = LOAD sin(theta) + bias."""
    delta = stiffness - w * w
    coef = LOAD / (delta * delta + LOSS**2)

    def particular(angle):
        sn, cs = np.sin(angle), np.cos(angle)
        return (bias / stiffness + coef * (delta * sn - LOSS * cs), coef * (delta * cs + LOSS * sn))

    x, v = particular(phase)
    decay = -LOSS / (2 * w * w)
    beta = np.sqrt(stiffness / (w * w) - decay * decay)
    a = initial[0] - x
    b = (initial[1] - v - decay * a) / beta
    cs, sn = np.cos(beta * span), np.sin(beta * span)
    damp = np.exp(decay * span)
    xp, vp = particular(phase + span)
    return xp + damp * (a * cs + b * sn), vp + damp * (
        (decay * a + beta * b) * cs + (decay * b - beta * a) * sn
    )


def arcs(z):
    amplitude, phase, angle, w, p = z
    limit = MU * p
    first = ((amplitude, 0.0), phase, angle, w, K + KT, KT * amplitude - limit)
    turn = advance(*first)
    second = (turn, phase + angle, np.pi - angle, w, K, limit)
    return first, second


def residual(z):
    amplitude, _, _, _, p = z
    a, b = arcs(z)
    x, v = advance(*b)
    return np.array([b[0][0] - amplitude + 2 * MU * p / KT, x + amplitude, v])


def integrals(z):
    """Integrate the two smooth pieces separately, then use half-wave symmetry."""
    co = si = loss = work = 0.0
    for init, phase, span, w, k, bias in arcs(z):
        grid = span * (NODES + 1) / 2
        x, v = advance(init, phase, grid, w, k, bias)
        sin = np.sin(phase + grid)
        co += span * (WEIGHTS @ (x * np.cos(phase + grid))) / np.pi
        si += span * (WEIGHTS @ (x * sin)) / np.pi
        loss += LOSS * span * (WEIGHTS @ (v * v))
        work += LOAD * span * (WEIGHTS @ (v * sin))
    return np.sqrt(co**2 + si**2), work, loss


def derivatives(z, objective):
    """Implicit first derivatives with no numerical differentiation of peak frequency."""

    def outputs(x):
        value = x[0] if objective == "wave" else integrals(x)[0]
        return np.append(residual(x), value)

    h = 1e-20
    jac = np.column_stack([np.imag(outputs(z + 1j * h * e)) / h for e in np.eye(5)])
    state = np.linalg.solve(jac[:3, :3], -jac[:3, 3:])
    return jac[3, 3:] + jac[3, :3] @ state


def speed_bound(z, panels):
    """Interpolation bound on velocity between nodes of each analytic solution.

    |v''| is bounded by the third derivative amplitudes of the forced and free
    components. The two outer cells use acceleration signs at the turnarounds.
    This treats the periodic closure tolerance separately from arithmetic roundoff.
    """
    margins = []
    largest = []
    for j, (init, phase, span, w, k, bias) in enumerate(arcs(z)):
        delta = k - w * w
        coef = LOAD / (delta * delta + LOSS**2)
        a = init[0] - bias / k - coef * (delta * np.sin(phase) - LOSS * np.cos(phase))
        v = init[1] - coef * (delta * np.cos(phase) + LOSS * np.sin(phase))
        decay = -LOSS / (2 * w * w)
        b = (v - decay * a) / np.sqrt(k / (w * w) - decay * decay)
        third = LOAD / np.hypot(delta, LOSS) + (k / (w * w)) ** 1.5 * np.hypot(a, b)
        grid = np.linspace(0.0, span, panels + 1)
        x, speed = advance(init, phase, grid, w, k, bias)
        h = span / panels
        # Exclude only the endpoint with zero velocity. Include the common switch.
        largest.append(np.max(speed[1:] if j == 0 else speed[:-1]))
        margin = -largest[-1] - third * h * h / 8
        tip = 0 if j == 0 else -1
        accel = (LOAD * np.sin(phase + grid[tip]) + bias - LOSS * speed[tip] - k * x[tip]) / (w * w)
        end_margin = (-accel if j == 0 else accel) - third * h
        if not (margin > 0 and end_margin > 0):
            raise RuntimeError("Additional reversal or insufficient velocity resolution")
        margins.append(margin)
    return max(largest), min(margins)


def check(z, panels=128):
    """Reject inadmissible results. The two arcs assume one half-cycle of descent."""
    amplitude, phase, angle, w, p = z
    if (
        not np.isfinite(z).all()
        or w <= 1
        or p <= 0
        or amplitude <= MU * p / KT
        or not 0 < angle < np.pi
        or panels < 2
    ):
        raise ValueError("Expected a partially sliding two-arc orbit")
    error = np.max(abs(residual(z)))
    if error > 1e-9:
        raise RuntimeError(f"Half-period closure defect {error}")
    velocity, margin = speed_bound(z, panels)
    first, work, loss = integrals(z)
    friction = 4 * MU * p * (amplitude - MU * p / KT)
    gap = abs(work - loss - friction)
    if gap > 1e-7 or not np.isfinite(gap):
        raise RuntimeError(f"Energy error {gap}")
    return dict(
        preload=p,
        omega=w,
        max_x=amplitude,
        first=first,
        phase=phase,
        stick_rad=angle,
        closure=error,
        work=work,
        viscous=loss,
        friction=friction,
        energy_error=gap,
        sampled_max_velocity=velocity,
        interior_margin=margin,
    )


def orbit(z, w, p):
    """Resolve the orbit without imposing stationarity, using a nearby point."""

    def state(q):
        return np.r_[q, w, p]

    answer = root(lambda q: residual(state(q)), z[:3], tol=1e-12)
    new = state(answer.x)
    check(new)
    return new


def curvature(z, objective, step=0.001):
    """Differentiate the implicit gradients on separately corrected orbits."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Positive relative step required")
    w, p = z[-2:]
    cols = []
    for dw, dp in ((w * step, 0.0), (0.0, p * step)):
        plus = derivatives(orbit(z, w + dw, p + dp), objective)
        minus = derivatives(orbit(z, w - dw, p - dp), objective)
        cols.append((plus - minus) / (2 * (dw + dp)))
    h = np.column_stack(cols)
    if not h[0, 0] < 0:
        raise RuntimeError("Stationary point is not a local frequency maximum")
    return h[0, 0], h[1, 1] - h[1, 0] * h[0, 1] / h[0, 0]


def peak(objective="wave", preload=None, seed=None):
    """Solve for a stationary response peak. Free preload adds one stationary condition."""
    if objective not in ("wave", "first"):
        raise ValueError(objective)
    if preload is not None and not (np.isfinite(preload) and preload > 0):
        raise ValueError("Positive preload required")
    guess = single_harmonic()
    if seed is None:
        seed = [guess["amplitude"], np.pi, np.pi / 2, guess["omega"], guess["preload"]]
    n = 5 if preload is None else 4

    def coordinates(x):
        return x if preload is None else np.append(x, preload)

    def equations(x):
        z = coordinates(x)
        gradient = derivatives(z, objective)
        return np.r_[residual(z), gradient * np.array([1.0, 100.0])][:n]

    answer = root(equations, np.asarray(seed)[:n], tol=1e-11)
    z = coordinates(answer.x)
    metrics = check(z)
    err = np.max(abs(equations(answer.x)))
    if not np.isfinite(err) or err > 1e-8:
        raise RuntimeError(f"Stationarity error {err}")
    curv, env = curvature(z, objective)
    if preload is None and not env > 0:
        raise RuntimeError("Stationary peak is not a local envelope minimum")
    return z, dict(
        objective=objective,
        **metrics,
        stationarity=err,
        frequency_curvature=curv,
        envelope_curvature=env,
    )


def replay(z):
    """Independent time stepping using force clipping, without prescribing the switch time."""
    from scipy.integrate import solve_ivp

    amplitude, phase, _, w, p = z
    limit = MU * p

    def rhs(s, state):
        x, v = state
        force = np.clip(limit + KT * (x - amplitude), -limit, limit)
        return v, (LOAD * np.sin(phase + s) - K * x - LOSS * v - force) / (w * w)

    sol = solve_ivp(
        rhs,
        (0.0, np.pi),
        (amplitude, 0.0),
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        max_step=np.pi / 64,
    )
    gap = np.max(abs(sol.y[:, -1] + [amplitude, 0.0]))
    if not sol.success or not gap < 1e-7:
        raise RuntimeError(f"Independent replay failed: {gap}")
    return gap


def study():
    """Two objectives, common settings. Leave the paper value as a reference only."""
    best = []
    rows = []
    for name in ("wave", "first"):
        optimum, row = peak(name)
        best.append(dict(**row, replay_error=replay(optimum)))
        for p in sorted({*np.linspace(400.0, 500.0, 41), PAPER}):
            z, measure = peak(name, p, seed=optimum)
            rows.append(dict(**measure, replay_error=replay(z)))
    return best, rows


def plot(best, rows, path):
    import matplotlib.pyplot as plt

    fig, (ax, loop) = plt.subplots(1, 2, figsize=(11.7, 4.7), layout="constrained")
    for panel in (ax, loop):
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(alpha=0.2)
    for opt, key, color, title in zip(
        best,
        ("max_x", "first"),
        ("#056557", "#b34824"),
        ("Waveform maximum", "First harmonic"),
        strict=True,
    ):
        points = [r for r in rows if r["objective"] == opt["objective"]]
        p = [r["preload"] for r in points]
        y = [r[key] for r in points]
        ax.plot(p, y, lw=2, label=f"{title}, N* = {opt['preload']:.2f}", color=color)
        ax.plot(opt["preload"], opt[key], "o", color=color)
    ax.axvline(PAPER, ls="--", color="#34495e", lw=1.2, label=f"Paper text, N = {PAPER}")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, 0.995),
        frameon=True,
        edgecolor="none",
        framealpha=0.94,
        fontsize=9,
    )
    ax.set(
        xlabel="Preload $N_0$",
        ylabel="Peak response",
        title="A  |  Re-optimized frequency at each preload",
    )
    a, p = best[0]["max_x"], best[0]["preload"]
    level = MU * p
    turn = a - 2 * level / KT
    loop.fill([a, turn, -a, -turn], [level, -level, -level, level], color="#e2f1ef")
    for sign in (1, -1):
        loop.plot(
            [sign * a, sign * turn],
            [sign * level, -sign * level],
            lw=2.6,
            color="#056557",
            label="Stick" if sign == 1 else None,
        )
        loop.plot(
            [sign * turn, -sign * a],
            [-sign * level, -sign * level],
            lw=2.6,
            color="#b34824",
            label="Slide" if sign == 1 else None,
        )
    loop.text(
        0.5,
        0.5,
        f"Cycle work\n{best[0]['friction']:.3f}",
        ha="center",
        va="center",
        transform=loop.transAxes,
    )
    loop.legend(loc="lower right", frameon=False)
    loop.set(
        xlabel="Displacement x",
        ylabel="Friction force",
        title="B  |  Contact loop at the waveform optimum",
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New local output directory")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    best, rows = study()
    for name, data in (("single", [single_harmonic()]), ("optima", best), ("envelopes", rows)):
        with (out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    plot(best, rows, out / "preload.png")
    for row in best:
        print(
            f"{row['objective']}: N={row['preload']:.9f}, w={row['omega']:.9f}, replay={row['replay_error']:.4g}"
        )


if __name__ == "__main__":
    main()
