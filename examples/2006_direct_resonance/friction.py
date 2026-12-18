"""GT2006-90147, Figs. 3–4. Prescribed normal load with periodic lift-off."""

from math import pi
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from examples.peak_support import damper, figure, save, sharp_peak, sweep, waveform
from nhp import NewtonSolver, SolverError
from nhp.analysis.resonance import check_maximum, solve_peak
from nhp.analysis.sensitivity import SensitivitySolver

OUTPUT = Path(__file__).with_name("results")


def harmonic_peak(problem, path, order, lo, hi, waveform_seed):
    """式 (10–11) 的指定阶次驻点 / Solve the original harmonic peak equations."""

    def amplitude(item):
        return float(item[1][0, 2 * order : 2 * order + 2].norm())

    # A superharmonic can lie above the window for the waveform extremum.
    if order in (2, 3):
        hi = 9.0 / order
    seeds = [row for row in path if lo < row[0] < hi]
    w, q, _ = max([*seeds, waveform_seed], key=amplitude)
    name = "n0"
    value = float(problem.fn.n0)
    case = problem.with_parameters(n0=value)
    newton = NewtonSolver(case, max_iter=42, max_err=1e-9)
    try:
        peak = solve_peak(newton, name, value, w, q, harmonic=order)
        check_maximum(newton, name, peak)
        if lo < float(peak.frequency) < hi and peak.amplitude >= amplitude((w, q)) - 1e-6:
            return dict(
                harmonic_omega=float(peak.frequency),
                harmonic_peak=peak.amplitude,
                x_at_harmonic_peak=waveform(case, peak.coefficients),
            )
    except (SolverError, ValueError, RuntimeError):
        pass
    # No valid negative-curvature stationary point in this frequency window.
    return dict(harmonic_omega=None, harmonic_peak=None, x_at_harmonic_peak=None)


def maxima(problem, path, intervals):
    """搜索局部最大值，分支发生折返时保留弧长极值 / Refine regular peaks."""
    w = np.asarray([item[0] for item in path])
    x = np.asarray([waveform(problem, q) for _, q, _ in path])
    candidates = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])) + 1
    for order, (lo, hi) in enumerate(intervals, 1):
        indices = [j for j in candidates if lo < w[j] < hi]
        if not indices:
            continue
        i = max(indices, key=x.__getitem__)
        best = x[i]
        frequency, seed = w[i], path[i][1]
        status = "arc point"
        if w[i - 1] < w[i] < w[i + 1]:
            try:
                freq, amp, solved = sharp_peak(problem, w[i - 1], w[i + 1], path[i][1])
            except (SolverError, ValueError):
                pass  # A fold, mode switch or flat peak only supports a discrete estimate.
            else:
                if amp >= best - 1e-8:
                    frequency, best, seed, status = freq, amp, solved, "stationary"
        yield dict(
            order=order,
            omega=frequency,
            max_x=best,
            method=status,
            **harmonic_peak(problem, path, order, lo, hi, (frequency, seed, None)),
        )


def variable_load():
    """式 (24) / Resolve all ten harmonic amplitudes and compare phase choices."""
    fig3, ax3 = plt.subplots(2, 1, figsize=(9, 7), layout="constrained", sharex=True)
    profiles, peaks = [], []
    for drive, phase in [(100, 0), (100, -90), (100, 90), (10, 0), (50, 0), (200, 0), (400, 0)]:
        p = damper(loss=True, drive=drive, variation=320, phase=phase * pi / 180)
        path = list(sweep(p, 1.65, 20, ds=0.035))
        w = np.array([r[0] for r in path])
        x = np.array([waveform(p, q) for _, q, _ in path])
        a = np.array([np.linalg.norm(q.numpy().reshape(-1, 2)[1:], axis=1) for _, q, _ in path])
        for i, (_, q, residual) in enumerate(path):
            profiles.append(
                dict(
                    drive=drive,
                    phase_deg=phase,
                    omega=w[i],
                    max_x=x[i],
                    residual=residual,
                    **{f"H{j + 1}": v for j, v in enumerate(a[i])},
                )
            )
        local = list(maxima(p, path, [(5, 10), (3.1, 4.1), (2.05, 2.65)]))
        print("Figs 3-4", drive, phase, len(path), local, flush=True)
        for peak in local:
            paper = [6.68, 3.68, 2.48][peak["order"] - 1] if drive == 100 else None
            peaks.append(
                dict(
                    drive=drive,
                    phase_deg=phase,
                    **peak,
                    paper_omega=paper,
                    difference=peak["omega"] - paper if paper else None,
                    harmonic_difference=peak["harmonic_omega"] - paper
                    if paper and peak["harmonic_omega"]
                    else None,
                )
            )
        if drive == 100:
            if phase == 0:
                for i in range(10):
                    ax3[0].semilogy(w, a[:, i], lw=0.95, label=f"H{i + 1}")
                ax3[0].semilogy(w, x, color="black", label="Signed maximum", lw=1.8)
                # 图 3 固定 a=100，标记它与图 4 各条峰轨迹的交点。
                for row in local:
                    ax3[0].scatter(
                        row["omega"],
                        row["max_x"],
                        facecolors="white",
                        edgecolors="black",
                        s=38,
                        zorder=6,
                    )
                    if row["harmonic_omega"] is not None:
                        ax3[0].scatter(
                            row["harmonic_omega"],
                            row["harmonic_peak"],
                            color=ax3[0].lines[row["order"] - 1].get_color(),
                            marker="D",
                            s=36,
                            edgecolors="white",
                            zorder=5,
                        )
            line = ax3[1].plot(w, x, label=f"{phase:+d} deg")[0]
            for row in local:
                if row["harmonic_omega"]:
                    ax3[1].scatter(
                        row["harmonic_omega"],
                        row["x_at_harmonic_peak"],
                        color=line.get_color(),
                        marker="x",
                    )
    for reference in (6.68, 3.68, 2.48):
        ax3[1].axvline(reference, c=".5", ls="--", lw=0.9)
    ax3[0].set(title="Fig. 3   /   Printed load, a = 100", ylabel="Amplitude", ylim=(1e-5, 1e2))
    ax3[1].set(
        title="Normal-load phase test   /   dashed lines: paper",
        ylabel="Signed maximum",
        xlabel="Frequency (rad/s)",
    )
    save(OUTPUT, "fig34_sweeps", profiles)
    save(OUTPUT, "fig34_peaks", peaks)
    figure(OUTPUT, "fig3", fig3)


def harmonic_slope(problem, w, order, seed=None):
    """R=0 后计算式 (10) / Eliminate Q before evaluating the peak condition."""
    q = NewtonSolver(problem, max_iter=40, max_err=1e-12).solve_w_X(w, X0=seed)
    qw = SensitivitySolver(problem).solve1(problem.scalar(w), q, "w")
    selected = problem.harmonic_slice(0, order)
    return float(q[0, selected] @ qw[0, selected]), q


def slip_margin(q):
    """图 4，a=400。延续粘着时距反向滑移极限的最小余量 / Trial stick margin.

    The two phase brackets isolate the release of positive slip and a later
    minimum of T_trial + μN. Both lie strictly inside the closed interval.
    """
    a, b = q.detach().cpu().numpy().reshape(-1, 2).T
    h = np.arange(len(a))

    def edge(theta, sign):
        x = a @ np.cos(h * theta) + b @ np.sin(h * theta)
        return 30 * x + sign * 0.3 * (300 + 320 * np.sin(theta))

    def rate(theta, sign):
        dx = -(h * a) @ np.sin(h * theta) + (h * b) @ np.cos(h * theta)
        return 30 * dx + sign * 0.3 * 320 * np.cos(theta)

    release = brentq(rate, 0.8, 1.1, args=(-1,))
    minimum = brentq(rate, 2.38, 2.52, args=(1,))
    return edge(minimum, 1) - edge(release, -1)


def slip_onset(problem):
    """独立用事件条件定位切换 / Solve the grazing condition without response slopes."""
    newton = NewtonSolver(problem, max_iter=40, max_err=1e-12)
    return brentq(lambda w: slip_margin(newton.solve_w_X(w)), 3.449, 3.450, xtol=1e-13)


def corner_check():
    """图 4 的尖峰 / Compare the slopes on both sides of the slip transition."""
    p = damper(loss=True, drive=400, variation=320)
    w = slip_onset(p)
    rows = []
    for h in (-1e-4, -1e-6, -1e-7, 1e-7, 1e-6, 1e-4):
        slope, q = harmonic_slope(p, w + h, 2)
        rows.append(
            dict(
                drive=400,
                order=2,
                omega=w + h,
                offset=h,
                H2=float(q[0, 4:6].norm()),
                slope=slope,
                stick_margin=slip_margin(q),
            )
        )
    save(OUTPUT, "fig4_corner", rows)
