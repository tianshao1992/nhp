"""GT2006-90147, Figs. 1–2. FRFs and peak loci at constant normal load."""

from math import sqrt
from pathlib import Path

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

from examples.peak_support import damper, figure, save, sweep, waveform
from nhp import NewtonSolver, SolverError
from nhp.analysis.sensitivity import SensitivitySolver

from .friction import harmonic_peak, harmonic_slope, maxima

OUTPUT = Path(__file__).with_name("results")

# Original cases, including the extreme parameters used only in the side panels.
CASES = {
    1: (-10000, 0, 100, 200, 300, 400, 475.3, 600, 1000, 2000, 4000, 6000, 7000, 10000),
    2: (0, 5, 10, 30, 50, 100, 200, 500, 1000, 2000, 4000, 7000, 10000),
}
TAIL = (100, 500, 2000, 10000)
SHOWN = {1: (-10000, 100, 300, 1000, 2000, 4000, 10000), 2: (0, 5, 10, 30, 100)}


def settings(number, value):
    return (30, value) if number == 1 else (value, 2000)


def constant_peak(kt, preload, *, ds=0.08):
    problem = damper(loss=True, preload=preload, kt=kt)
    upper = max(16, 1.2 * sqrt(40 + kt))
    path = list(sweep(problem, 2, upper, ds=ds if kt < 200 else 0.18))
    peaks = list(maxima(problem, path, [(2, upper)]))
    if not peaks:
        raise ValueError("No interior maximum on this sweep.")
    peak = peaks[0]
    if peak["harmonic_peak"] is None:
        # Near a broad maximum the augmented Newton correction can stagnate.
        # Bracket the reduced equation, then recheck the complete equations.
        w = peak["omega"]
        seed = min(path, key=lambda r: abs(r[0] - w))[1]
        root = brentq(lambda x: harmonic_slope(problem, x, 1, seed)[0], w - 0.15, w + 0.15)
        _, q = harmonic_slope(problem, root, 1, seed)
        peak.update(harmonic_peak(problem, path, 1, 2, upper, (root, q, None)))
    rows = [
        dict(
            kt=kt,
            preload=preload,
            omega=w,
            max_x=waveform(problem, q),
            H1=float(q[0, 2:4].norm()),
            residual=r,
        )
        for w, q, r in path
    ]
    return rows, peak


def original_cases(number):
    """原有代表性扫频和验算点 / Keep both peak definitions at the original observables."""
    rows, peaks = [], []

    def evaluate(value):
        kt, n0 = settings(number, value)
        curve, peak = constant_peak(kt, n0)
        peaks.append(dict(kt=kt, preload=n0, **peak))
        if value in SHOWN[number] or (number == 2 and value in TAIL):
            rows.extend(curve)
        return peak["max_x"]

    for value in CASES[number]:
        evaluate(value)
    if number == 1:
        ans = minimize_scalar(
            evaluate, method="bounded", bounds=(405, 510), options={"xatol": 0.02}
        )
        if not ans.success:
            raise RuntimeError(ans.message)
        save(
            OUTPUT,
            "fig1_optimum",
            [dict(preload=ans.x, max_x=ans.fun, paper=475.3, delta=ans.x - 475.3)],
        )
    name = "preload" if number == 1 else "kt"
    peaks.sort(key=lambda row: row[name])
    save(OUTPUT, f"fig{number}_peaks", peaks)
    save(OUTPUT, f"fig{number}_sweeps", rows)
    return rows, peaks


def parameter_grid(number):
    """Refine the slipping region. Full stick requires μN₀ ≥ k_t × 62.5."""
    if number == 1:
        return np.r_[0:500:10, 500:1000:25, 1000:6200:100, 6200, 6240, 6250, 6260, 6300, 7000]
    return np.r_[
        0:9.5:0.5,
        9.5,
        9.59,
        9.6,
        9.61,
        9.7,
        9.8,
        9.9,
        10:20:0.5,
        20:50:1.5,
        50:100:2.5,
        np.geomspace(100, 10000, 45),
    ]


def correct(problem, w, seed, *, harmonic):
    """局部 Newton 校正 / Eliminate Q, solve the stationary equation and verify curvature."""
    newton = NewtonSolver(problem, max_iter=35, max_err=2e-12)
    sensitivity = SensitivitySolver(problem)
    for _ in range(10):
        q = newton.solve_w_X(w, X0=seed)
        qw, qww = sensitivity.solve2(problem.scalar(w), q, ("w", "w"))
        if harmonic:
            # Eq. (10). Differentiate H1² / 2 along R(Q,ω)=0.
            y, d, dd = (u[0, 2:4] for u in (q, qw, qww))
            slope, curvature = float(y @ d), float(d @ d + y @ dd)
        else:
            slope = float(sensitivity.sen1_cal(q, qw, absolute=False)[0])
            curvature = float(sensitivity.sen2_cal(q, qw, qww, absolute=False)[0])
        if not np.isfinite([slope, curvature]).all() or curvature >= 0:
            raise ValueError("Expected negative curvature.")
        correction = slope / curvature
        if abs(correction) < 1e-9:
            return w, q
        w, seed = w - correction, q
    raise ValueError("Peak correction did not converge.")


def backbone(number, peaks):
    """Keep the original peak rows. Interpolation only predicts the starting frequency."""
    name = "preload" if number == 1 else "kt"
    prior = {p[name]: p for p in peaks}
    predict = PchipInterpolator(sorted(prior), [prior[value]["omega"] for value in sorted(prior)])
    rows = []
    seed = None
    for value in sorted(set(parameter_grid(number)) | set(prior)):
        if value in prior:
            rows.append(prior[value])
            continue
        kt, n0 = settings(number, value)
        p = damper(loss=True, preload=n0, kt=kt)
        try:
            w, q = correct(p, float(predict(value)), seed, harmonic=False)
            wh, qh = correct(p, w, q, harmonic=True)
            seed = q
            item = dict(
                order=1,
                omega=w,
                max_x=waveform(p, q),
                method="stationary",
                harmonic_omega=wh,
                harmonic_peak=float(qh[0, 2:4].norm()),
                x_at_harmonic_peak=waveform(p, qh),
            )
        except (SolverError, ValueError) as error:
            print("Retry", name, value, error, flush=True)
            seed = None
            try:
                _, item = constant_peak(kt, n0)
            except (SolverError, ValueError) as retry:
                print("No accepted peak", name, value, retry, flush=True)
                item = dict(
                    order=1,
                    omega=None,
                    max_x=None,
                    method="failed",
                    harmonic_omega=None,
                    harmonic_peak=None,
                    x_at_harmonic_peak=None,
                )
        rows.append(dict(kt=kt, preload=n0, **item))
    save(OUTPUT, f"fig{number}_backbone", rows)
    return rows


def coordinates(rows, harmonic):
    """Use NaN to break the line at unverified maxima. Never sort by frequency."""
    keys = ("harmonic_omega", "harmonic_peak") if harmonic else ("omega", "max_x")
    xy = np.array([[row[k] for k in keys] for row in rows], dtype=float)
    if not harmonic:
        xy[[r["method"] != "stationary" for r in rows]] = np.nan
    xy[~np.isfinite(xy).all(axis=1)] = np.nan
    return xy.T


def plot(number, curves, peaks, locus):
    """Overlay each locus on its own response observable, in parameter order."""
    widths = (1.85, 1) if number == 1 else (1.55, 1, 1)
    fig, axes = plt.subplots(
        2,
        len(widths),
        figsize=(13 if number == 1 else 16.5, 7.5),
        width_ratios=widths,
        layout="constrained",
    )
    ax = axes[:, [0, -1]]
    name = "preload" if number == 1 else "kt"
    symbol = r"$N_0$" if number == 1 else r"$k_t$"
    fixed = r"$k_t=30$" if number == 1 else r"$N_0=2000$"
    selected = {r[name]: r for r in peaks}
    colors = ("#0072B2", "#DD7850", "#188C7D", "#8465B7", "#BC4869", "#9A7418", "#488043")
    parameters = [r[name] for r in locus]
    fig.suptitle(
        f"Fig. {number}    /    Constant normal load       {fixed},      "
        + r"$\mu=0.3$,      $a=100$",
        fontsize=15,
    )
    for i, observable in enumerate(("max_x", "H1")):
        main = ax[i, 0]
        harmonic = i == 1
        omega, amplitude = coordinates(locus, harmonic)
        for value, color in zip(SHOWN[number], colors):
            curve = [r for r in curves if r[name] == value]
            w = np.array([r["omega"] for r in curve])
            a = np.array([r[observable] for r in curve])
            wp, ap = coordinates([selected[value]], harmonic)
            if np.isfinite(wp[0]):
                # Include the corrected peak on each monotone FRF, without changing the raw CSV.
                if np.all(np.diff(w) > 0):
                    pos = np.searchsorted(w, wp[0])
                    w, a = np.insert(w, pos, wp[0]), np.insert(a, pos, ap[0])
                main.scatter(wp, ap, color=color, edgecolors="white", s=48, lw=1.0, zorder=5)
            label = f"{symbol} = {value:g}"
            main.plot(w, a, color=color, lw=1.55, label=label)
        main.plot(
            omega,
            amplitude,
            color="#141e2a",
            lw=2.15,
            ls="--",
            label="Peak locus",
            zorder=4,
            path_effects=[effects.withStroke(linewidth=3.7, foreground="white")],
        )
        main.set(
            xlim=(4.5, 10.8) if number == 1 else (4, 16),
            ylim=(0, 68),
            xlabel="Frequency (rad/s)",
            ylabel=r"$A_1$" if harmonic else r"$\max_\theta x$",
            title="First harmonic    /    Eq. (10)"
            if harmonic
            else "Maximum displacement over one cycle",
        )
        if number == 2:
            # The narrow low-frequency panel omits most of the large-k_t locus.
            tail = axes[i, 1]
            for value, color in zip(TAIL, colors[4:] + colors[0:1]):
                rows = [r for r in curves if r["kt"] == value]
                tail.loglog(
                    [r["omega"] for r in rows],
                    [r[observable] for r in rows],
                    color=color,
                    label=rf"$k_t={value}$",
                    lw=1.45,
                )
                wp, ap = coordinates([selected[value]], harmonic)
                tail.scatter(wp, ap, s=42, color=color, edgecolor="white", zorder=6)
            tail.plot(
                omega,
                amplitude,
                "--",
                color="#141e2a",
                lw=2,
                zorder=4,
                path_effects=[effects.withStroke(linewidth=3.7, foreground="white")],
            )
            tail.set(
                xlim=(9, 120),
                ylim=(0.001, 28),
                xlabel="Frequency (rad/s)",
                ylabel=main.get_ylabel(),
                title="High stiffness   /   log scales",
            )
        label = "First harmonic" if harmonic else "Maximum displacement"
        for index, data in enumerate((omega, amplitude)):
            ax[index, 1].plot(
                parameters,
                data,
                label=label,
                lw=1.9,
                color=("#12607d", "#da612e")[i],
                ls=("-", "--")[i],
            )
    for i, axis in enumerate(ax[:, 1]):
        axis.set(
            title=["Peak frequency", "Peak amplitude"][i],
            xlabel=symbol,
            ylabel=["Frequency (rad/s)", "Displacement"][i],
        )
        if number == 2:
            axis.set_xscale("symlog", linthresh=10)
            axis.set_yscale("log")
        else:
            axis.set_xscale("symlog", linthresh=500)
            axis.set_xticks(
                [-10000, -1000, 0, 500, 2000, 10000],
                ["−10,000", "−1,000", "0", "500", "2,000", "10,000"],
            )
    if number == 1:
        ax[1, 1].axvline(475.3, ls=":", color=".35", label="Paper   475.3")
    figure(OUTPUT, f"fig{number}", fig)


def constant_load(figures=(1, 2)):
    """图1–2 / Continue the maxima between the paper's representative sweeps."""
    for number in figures:
        curves, peaks = original_cases(number)
        locus = backbone(number, peaks)
        plot(number, curves, peaks, locus)
        print(f"Fig. {number}: {len(curves)} FRF points, {len(locus)} peak cases", flush=True)


if __name__ == "__main__":
    constant_load()
