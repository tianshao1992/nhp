"""GT2006-90147, Figs. 5–6. Distinguish the printed force from a continuous gap."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import brentq

from examples.peak_support import figure, oscillator, phase_section, save, sweep, waveform
from nhp import SolverError
from nhp.forces import Gap
from nhp.forces.analytic.fourier import basis, interval_matrix, weights
from nhp.forces.events import closed_spans, find_crossings

OUTPUT = Path(__file__).with_name("results")


@dataclass
class PrintedStop:
    """按式 (23) 字面计算 f = k x 1_{x≥g} / Discontinuous spring, first derivative only."""

    g: float
    k: float
    DOF = (0,)

    def get_f(self, x, dx, d2x):
        return torch.where(x >= self.g, self.k * x, 0.0)

    def prepare_analytic(self, pairs, samples):
        nh = len(pairs)
        q = pairs.flatten()
        q[1] = 0
        penetration = q.copy()
        penetration[0] -= self.g
        phases, moving, closed = find_crossings(penetration.reshape(nh, 2))
        left, right = closed_spans(closed)
        matrix = np.zeros((q.size, q.size))
        for i, j in zip(left, right):
            matrix += self.k * interval_matrix(nh, phases[i], phases[j])
        jacobian = matrix.copy()
        # 跨越时力跳变 kg，边界导数不能省略 / Jump term from moving endpoints.
        for phase in phases[:-1][moving[:-1]]:  # 0 and 2π are one crossing.
            b = basis(phase, nh)
            speed = abs(basis(phase, nh, order=1) @ q)
            if not speed:
                raise ValueError("The printed stop has no regular tangent at grazing.")
            jacobian += self.k * self.g / speed * np.outer(weights(nh) * b, b)
        return SimpleNamespace(
            force=(matrix @ q).reshape(pairs.shape), jacobian=jacobian, parameters=()
        )


def gap_problem(k, g, law):
    if law == "printed":
        return oscillator(PrintedStop(g, k))
    if law == "continuous":
        return oscillator(Gap((0,), g, k, integration="event"), dc=k * max(-g, 0))
    raise ValueError("unknown gap law")


def response(k, g, law):
    p = gap_problem(k, g, law)
    best = None

    def trace(start, stop):
        nonlocal best
        rows = []
        try:
            for w, q, residual in sweep(p, start, stop, ds=0.08):
                if best is None or waveform(p, q) > best[0]:
                    best = (waveform(p, q), np.r_[q.numpy().ravel(), w])
                rows.append(
                    dict(
                        law=law,
                        k=k,
                        g=g,
                        start=start,
                        omega=w,
                        max_x=waveform(p, q),
                        abs_x=waveform(p, q, absolute=True),
                        H1=float(q[0, 2:4].norm()),
                        residual=residual,
                    )
                )
        except SolverError as exc:
            if not rows:
                raise
            return rows, str(exc).splitlines()[0]
        return rows, "complete"

    rows, status = trace(20, 2)
    end = rows[-1]["omega"]
    delta = None
    if status != "complete":
        # 擦碰两侧的切线不同。Independently approach the same grazing point from both ends.
        reverse, stop = trace(2, 20)
        delta = abs(end - reverse[-1]["omega"])
        if stop == "complete":
            rows, status = reverse, stop
        else:
            rows += reverse[::-1]
            if delta < 0.01:
                status = "two-sided"
    peak = max(rows, key=lambda r: r["max_x"])
    return (
        rows,
        dict(**peak, termination=status, first_end_frequency=end, second_end_delta=delta),
        best[1],
    )


def linear_seed(problem, closed=False):
    """共振处 a₁=−100/1.6 / Exact solution on the separated or fully closed branch."""
    z = np.zeros(problem.size + 1)
    z[2] = -100 / 1.6
    z[-1] = np.sqrt(40 + (problem.fn.k if closed else 0))
    return z


def section_peak(problem, seed, step=0.001):
    """求 γ_φ=0，逐侧重算邻点 / Verify both slopes and both signed maxima."""
    w, q, derivative, _ = phase_section(problem, 0, seed)
    center = np.r_[q.numpy().ravel(), w]

    def slope(angle):
        return phase_section(problem, angle, center)[2]

    angle = 0.0 if abs(derivative) < 1e-12 else brentq(slope, -0.035, 0.035, xtol=1e-11)
    w, q, derivative, residual = phase_section(problem, angle, center)
    peak = waveform(problem, q)
    if min(abs(peak - problem.fn.g), abs(-waveform(problem, -q) - problem.fn.g)) < 1e-8:
        raise ValueError("A grazing peak has no regular contact neighborhood")
    state = np.r_[q.numpy().ravel(), w]
    left = phase_section(problem, angle - step, state)
    right = phase_section(problem, angle + step, state)
    drops = [peak - waveform(problem, side[1]) for side in (left, right)]
    if (w - left[0]) * (right[0] - w) <= 0:
        raise ValueError("The local phase interval contains a frequency fold")
    if not (left[2] > 0 > right[2] and min(drops) > 0 and abs(derivative) < 1e-6):
        raise ValueError("No regular local maximum in the phase section")
    if max(residual, left[3], right[3]) > 1e-8 or not (w > 0 and q[0, 2] < 0):
        raise ValueError("Invalid phase section or equilibrium residual")
    # 跨越点个数必须一致 / Avoid accepting a derivative jump at grazing.
    crossings = []
    for coeff in (left[1], q, right[1]):
        x = coeff.numpy().reshape(-1, 2).copy()
        x[0, 0] -= problem.fn.g
        _, moving, _ = find_crossings(x)
        crossings.append(int(sum(moving[:-1])))
    if len(set(crossings)) != 1:
        raise ValueError("Contact topology changed in the peak neighborhood")
    return dict(
        omega=w,
        max_x=peak,
        residual=residual,
        angle=angle,
        slope=derivative,
        omega_phi=(right[0] - left[0]) / (2 * step),
        step=step,
        left_drop=drops[0],
        right_drop=drops[1],
        left_slope=left[2],
        right_slope=right[2],
        crossings=crossings[1],
    ), center


def local_profile(problem, angle, seed):
    """大刚度未贯通扫频区仅画实算相位段 / Trace the local FRF on both sides."""
    sides = []
    for sign in (-1, 1):
        state = seed
        side = []
        for phi in angle + sign * np.linspace(0, 0.6, 41):
            w, q, _, residual = phase_section(problem, phi, state)
            state = np.r_[q.numpy().ravel(), w]
            side.append(
                dict(
                    k=problem.fn.k,
                    g=problem.fn.g,
                    angle=phi,
                    omega=w,
                    max_x=waveform(problem, q),
                    residual=residual,
                )
            )
        sides.append(side)
    return sides[0][:0:-1] + sides[1]


def backbone(number, law, local=None):
    """Continue from a linear resonance. Never bridge the grazing limits g=±62.5."""
    seed = linear_seed(gap_problem(0, 0, law))
    rows = []

    def follow(k, g, state, segment):
        problem = gap_problem(k, g, law)
        peak, next_state = section_peak(problem, state)
        rows.append(dict(law=law, k=k, g=g, **peak, segment=segment))
        if local is not None and number == 5 and law == "printed" and k in (5000, 10000):
            local.extend(local_profile(problem, peak["angle"], next_state))
        return next_state

    if number == 5:
        stiffness = np.r_[0:101:5, 120:501:20, 550:2001:50, 2125:10001:125]
        for k in stiffness:
            seed = follow(int(k), 10, seed, "contact")
    elif number == 6:
        # 在 g=0 从线性解增刚。Trace outwards from zero gap in both directions.
        for k in (20, 50):
            w, q, _, _ = phase_section(gap_problem(k, 0, law), 0, seed)
            seed = np.r_[q.numpy().ravel(), w]
        origin = follow(100, 0, seed, "contact")
        for sign in (-1, 1):
            seed = origin
            for gap in range(1, 63):
                seed = follow(100, gap * sign, seed, "contact")
            # Separate linear seeds beyond the grazing boundary. No extrapolation.
            for gap in (63, 65, 70, 80, 90, 100):
                p = gap_problem(100, gap * sign, law)
                follow(100, gap * sign, linear_seed(p, sign < 0), "closed" if sign < 0 else "open")
        rows.sort(key=lambda row: row["g"])
    else:
        raise ValueError("Expected Fig. 5 or 6")
    return rows


def stiff_branch(seed):
    """双向扫频不易通过高刚度擦碰点，沿刚度延拓共振截面。"""
    for k in range(2000, 10001, 250):
        p = oscillator(PrintedStop(10, k))
        center, q, _, _ = phase_section(p, 0.0, seed)
        seed = np.r_[q.numpy().ravel(), center]
        angle = brentq(lambda a: phase_section(p, a, seed)[2], -0.035, 0.035, xtol=1e-10)
        omega, q, _, residual = phase_section(p, angle, seed)
        yield dict(
            k=k,
            g=10,
            omega=omega,
            angle=angle,
            max_x=waveform(p, q),
            abs_x=waveform(p, q, absolute=True),
            H1=float(q[0, 2:4].norm()),
            residual=residual,
        )


def first_harmonic_limit(k, g):
    """控制试验 / Energy balance saturates at a₁=−a/1.6, b₁=0 for H=1."""
    p = oscillator(PrintedStop(g, k), harmonics=1)
    amp = 100 / 1.6

    def balance(mean, w):
        q = p.coefficients([mean, 0, -amp, 0])
        residual, _ = p.equilibrium(q, p.scalar(w), False)
        return residual.numpy()[0]

    mean = brentq(lambda v: balance(v, 0)[0], -amp, amp, xtol=1e-13)
    w = np.sqrt(-balance(mean, 0)[2] / amp)
    return dict(
        k=k,
        g=g,
        omega=w,
        H1=amp,
        mean=mean,
        max_x=amp + mean,
        residual=np.linalg.norm(balance(mean, w)),
    )


def control():
    rows = [first_harmonic_limit(k, 10) for k in (0, 20, 50, 100, 400, 800, 2000, 5000, 10000)]
    rows += [first_harmonic_limit(100, g) for g in (-100, -50, -20, -10, 0, 20, 50, 100)]
    save(OUTPUT, "fig56_H1_limit", rows)


CASES = {
    5: [0, 20, 50, 100, 400, 800, 2000, 5000, 10000],
    6: [-100, -50, -20, -10, 0, 10, 20, 50, 100],
}
LAWS = ("printed", "continuous")


def plot_response(ax, number, law, profiles, path, local):
    """叠加同一观测量的峰点，分段绘制 / No lines across grazing or interrupted sweeps."""
    name = "k" if number == 5 else "g"
    colors = (
        "#1976ac",
        "#ce6330",
        "#00826b",
        "#875998",
        "#af405e",
        "#8c661b",
        "#007f9b",
        "#5253a2",
        "#dd753d",
    )
    panels = [ax]
    if number == 5:
        detail = ax.inset_axes([0.64, 0.145, 0.335, 0.37])
        detail.set(xlim=(10.3, 11.7), ylim=(9.5, 23.5), title="High stiffness")
        detail.tick_params(labelsize=8)
        detail.grid(alpha=0.22)
        detail.spines[["right", "top"]].set_visible(False)
        panels.append(detail)
    handles, labels = [], []
    for value, color in zip(CASES[number], colors):
        group = [r for r in profiles if r["law"] == law and r[name] == value]
        parts = [[r for r in group if r["start"] == start] for start in (20, 2)]
        part_only = number == 5 and law == "printed" and value in (5000, 10000)
        if part_only:
            parts.append([r for r in local if r["k"] == value])
        for part in parts:
            if not part:
                continue
            for panel in panels:
                line = panel.plot(
                    [r["omega"] for r in part], [r["max_x"] for r in part], color=color, lw=1.4
                )[0]
        handles.append(line)
        labels.append(f"{name}={value}" + (" (partial)" if part_only else ""))

    points = [r for r in path if r["law"] == law]
    for panel in panels:
        for segment in dict.fromkeys(r["segment"] for r in points):
            rows = [r for r in points if r["segment"] == segment]
            locus = panel.plot(
                [r["omega"] for r in rows],
                [r["max_x"] for r in rows],
                color="#162739",
                lw=2,
                ls=(0, (4, 2)),
                zorder=4,
            )[0]
        for value, color in zip(CASES[number], colors):
            peak = next(r for r in points if r[name] == value)
            panel.scatter(
                peak["omega"], peak["max_x"], s=40, facecolor=color, edgecolor="white", zorder=5
            )
    ax.legend(
        [*handles, locus],
        [*labels, "Peak locus"],
        loc="upper right",
        ncols=2,
        frameon=False,
        fontsize=8,
    )
    ax.set(title=f"Fig. {number}   /   {law}", xlabel="Frequency (rad/s)", ylabel="Signed maximum")


def plot(number, profiles, peaks, refined, path, local):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    name = "k" if number == 5 else "g"
    for i, law in enumerate(LAWS):
        plot_response(axes[i, 0], number, law, profiles, path, local)
        # 原图右侧仍然比较弧长扫频的离散样本 / Preserve the sampled-sweep control.
        data = [
            r for r in peaks if r["law"] == law and r["termination"] in ("complete", "two-sided")
        ]
        for key, label in [("max_x", "Signed"), ("abs_x", "Absolute"), ("H1", "Fundamental")]:
            axes[i, 1].scatter([r[name] for r in data], [r[key] for r in data], label=label, s=22)
        if number == 5:
            if law == "printed":
                axes[i, 1].plot(
                    [r["k"] for r in refined],
                    [r["max_x"] for r in refined],
                    lw=1.4,
                    label="Phase continuation",
                )
            axes[i, 1].set_xscale("symlog", linthresh=20)
        axes[i, 1].set(
            title="At largest signed sample of each covered sweep",
            xlabel=name,
            ylabel="Amplitude",
        )
    figure(OUTPUT, f"fig{number}", fig)


def run():
    control()
    for number, values in CASES.items():
        profiles, peaks, refined, path, local = [], [], [], [], []
        for law in LAWS:
            for value in values:
                k, g = (value, 10) if number == 5 else (100, value)
                rows, peak, seed = response(k, g, law)
                if number == 5 and law == "printed" and k == 2000:
                    refined = list(stiff_branch(seed))
                    save(OUTPUT, "fig5_stiff_branch", refined)
                    print("Fig. 5 stiff branch", refined[-1], flush=True)
                print("Fig.", number, len(rows), peak, flush=True)
                profiles.extend(rows)
                peaks.append(peak)
            path.extend(backbone(number, law, local))
        save(OUTPUT, f"fig{number}_sweeps", profiles)
        save(OUTPUT, f"fig{number}_peaks", peaks)
        save(OUTPUT, f"fig{number}_backbone", path)
        if local:
            save(OUTPUT, "fig5_local_phase", local)
        plot(number, profiles, peaks, refined, path, local)


if __name__ == "__main__":
    run()
