"""GT2006-90147 · Fig. 7. Independent signed and harmonic resonance loci."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from examples.peak_support import cubic_orbit, cubic_peak, figure, save, waveform
from nhp.analysis.sensitivity import SensitivitySolver

OUTPUT = Path(__file__).with_name("results")
SHOWN = (0.01, 1, 3, 10, 30)


def stiffness_grid():
    """低刚度过渡段加密，保留原整数点 / Resolve the transition from linear stiffness."""
    return np.unique(np.r_[np.geomspace(0.01, 1, 101), np.geomspace(1, 30, 101), 1:31])


def chart(p, phi, w, q):
    """解截面切线方程 / Differentiate R=0 and a₁ sin φ + b₁ cos φ=0."""
    c, s = np.cos(phi), np.sin(phi)
    section = np.zeros(p.size + 1)
    section[2:4] = [s, c]
    _, j = p.equilibrium(q, p.scalar(w), True, frequency=True)
    matrix = np.vstack([j.numpy()[0], section])
    rhs = np.zeros(p.size + 1)
    rhs[-1] = -c * q[0, 2] + s * q[0, 3]
    tangent = np.linalg.solve(matrix, rhs)
    return matrix, tangent


def harmonic_slope(p, phi):
    """式 (10) 分子 / d(A₁²/2)/dφ, with ω an unknown, including near a fold."""
    w, q, _, _ = cubic_orbit(p, phi)
    _, tangent = chart(p, phi, w, q)
    return q.numpy()[0, 2:4] @ tangent[2:4]


def check_peak(p, phi, w, q, *, harmonic):
    """驻点处 d²A/dω²=Aφφ/ωφ² / Reject folds and non-maximal stationary points."""
    matrix, tangent = chart(p, phi, w, q)
    dq = p.coefficients(tangent[:-1])
    dw = tangent[-1]
    if abs(dw) < 1e-10:
        raise ValueError("Stationary point coincides with a frequency fold")

    # 二次微分同一个增广系统 / Its second derivative uses the same bordered matrix.
    nonlinear = p.aft.get_directional_jacobian(dq)[0].numpy()
    aw = p.linear.get_DADw(p.scalar(w))[0].numpy()
    aww = p.linear.get_D2ADw2(p.scalar(w))[0].numpy()
    rhs = -(nonlinear + 2 * dw * aw) @ tangent[:-1] - dw**2 * aww @ q.numpy()[0]
    dsection = -2 * (np.cos(phi) * tangent[2] - np.sin(phi) * tangent[3])
    second = np.linalg.solve(matrix, np.r_[rhs, dsection])
    if harmonic:
        u, v = q.numpy()[0, 2:4], tangent[2:4]
        slope = (u @ v) / np.linalg.norm(u)
        curvature = (v @ v + u @ second[2:4] - slope**2) / np.linalg.norm(u)
    else:
        sensitivity = SensitivitySolver(p)
        ddq = p.coefficients(second[:-1])
        slope = float(sensitivity.sen1_cal(q, dq, absolute=False)[0])
        curvature = float(sensitivity.sen2_cal(q, dq, ddq, absolute=False)[0])
    if not (abs(slope) < 1e-8 and curvature < 0):
        raise ValueError(f"Invalid peak at k={p.fn.k}: slope={slope}, curvature={curvature}")
    return dw, slope, curvature / dw**2


def peak_pair(k):
    """两条轨迹分别求解 / The H1 at the signed maximum is only a cross-check."""
    p, w, q, residual = cubic_peak(k)
    phi = np.arctan2(float(q[0, 3]), -float(q[0, 2]))
    dw, slope, curvature = check_peak(p, phi, w, q, harmonic=False)

    phi1 = brentq(lambda angle: harmonic_slope(p, angle), -0.1, 0.1, xtol=1e-13)
    w1, q1, _, r1 = cubic_orbit(p, phi1)
    dw1, slope1, curvature1 = check_peak(p, phi1, w1, q1, harmonic=True)

    original = dict(
        k=k,
        omega=w,
        max_x=waveform(p, q),
        H1=float(q[0, 2:4].norm()),
        residual=residual,
        H1_model_omega=np.sqrt(40 + 0.75 * k * 31.25**2),
        paper_fit=27.4 * np.sqrt(k),
    )
    pair = dict(
        k=k,
        omega=w,
        max_x=original["max_x"],
        harmonic_omega=w1,
        harmonic_peak=float(q1[0, 2:4].norm()),
        angle=phi,
        harmonic_angle=phi1,
        omega_phi=dw,
        harmonic_omega_phi=dw1,
        slope_phi=slope,
        harmonic_slope_phi=slope1,
        curvature=curvature,
        harmonic_curvature=curvature1,
        residual=residual,
        harmonic_residual=r1,
    )
    return p, original, pair


def frequency_response(p, pair):
    """保留折返顺序，加入两个驻点 / Insert both peak sections in phase order."""
    angles = np.unique(
        np.r_[
            -np.pi / 2 + np.geomspace(6.25e-5, 0.07, 50),
            np.linspace(-1.5, 1.51, 135),
            np.linspace(-0.1, 0.1, 41),
            pair["angle"],
            pair["harmonic_angle"],
        ]
    )
    for angle in angles:
        w, q, _, residual = cubic_orbit(p, angle)
        yield dict(
            k=p.fn.k,
            angle=angle,
            omega=w,
            max_x=waveform(p, q),
            H1=float(q[0, 2:4].norm()),
            residual=residual,
        )


def plot(profiles, peaks, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(top=0.91, bottom=0.08, left=0.08, right=0.975, wspace=0.2, hspace=0.32)
    colors = ("#1976ac", "#ce6330", "#00826b", "#875998", "#af405e")
    handles = []
    for ax, x, y, amplitude, title in [
        (axes[0, 0], "omega", "max_x", "max_x", r"Signed maximum   $\gamma=\max_\theta x$"),
        (
            axes[0, 1],
            "harmonic_omega",
            "harmonic_peak",
            "H1",
            r"Eq. (10)   $A_1=\sqrt{a_1^2+b_1^2}$",
        ),
    ]:
        inset = ax.inset_axes([0.50, 0.34, 0.46, 0.36])
        for k, color in zip(SHOWN, colors):
            rows = [r for r in profiles if r["k"] == k]
            line = ax.semilogy(
                [r["omega"] for r in rows], [r[amplitude] for r in rows], color=color, lw=1.4
            )[0]
            if ax is axes[0, 0]:
                handles.append(line)
        for panel in (ax, inset):
            locus = panel.plot(
                [r[x] for r in pairs],
                [r[y] for r in pairs],
                color="#162739",
                lw=1.9,
                ls=(0, (5, 2)),
            )[0]
            for k, color in zip(SHOWN, colors):
                peak = next(r for r in pairs if r["k"] == k)
                panel.scatter(peak[x], peak[y], s=38, facecolor=color, edgecolor="white", zorder=4)
        if ax is axes[0, 0]:
            handles.append(locus)
        inset.set(xlim=(5, 32), title="Peak locus · detail")
        # 两种峰纵坐标范围不同 / Fit the local backbone, independent of the log FRF scale.
        visible = [r[y] for r in pairs if r[x] <= 32]
        inset.set_ylim(min(visible) - 0.08, max(visible) + 0.08)
        inset.tick_params(labelsize=8)
        inset.grid(alpha=0.22)
        inset.spines[["right", "top"]].set_visible(False)
        ax.set(
            title=title,
            xlabel="Frequency (rad/s)",
            ylabel="Peak displacement",
            xlim=(0, 160),
            ylim=(0.0013, 50),
        )
    fig.legend(
        handles,
        [f"k = {k:g}" for k in SHOWN] + ["Direct resonance locus"],
        ncols=6,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.992),
    )
    k = [r["k"] for r in peaks]
    frequency, amplitude = axes[1]
    frequency.loglog(k, [r["omega"] for r in peaks], label="HB, H = 10", lw=2)
    frequency.loglog(k, [r["paper_fit"] for r in peaks], "--", label=r"Paper fit $27.4\sqrt{k}$")
    frequency.set(
        title="Fig. 7   /   Resonance frequency",
        xlabel="Cubic stiffness k",
        ylabel="Frequency (rad/s)",
    )
    # 在频率主图上两条轨迹重合 / Resolve their separation on its own scale.
    delta = frequency.inset_axes([0.59, 0.12, 0.375, 0.355])
    delta.loglog(k, [r["harmonic_omega"] - r["omega"] for r in pairs], color="#655295", lw=1.7)
    delta.set_title(r"$\omega_{A_1} - \omega_{\gamma}$ (rad/s)", fontsize=10)
    delta.tick_params(labelsize=8)
    delta.grid(alpha=0.22)
    delta.spines[["right", "top"]].set_visible(False)
    amplitude.semilogx(k, [r["max_x"] for r in pairs], label=r"Signed peak $\gamma_*$", lw=2)
    amplitude.semilogx(
        k, [r["harmonic_peak"] for r in pairs], label=r"Fundamental peak $A_{1*}$", lw=2
    )
    amplitude.set(
        title="Direct peak amplitudes", xlabel="Cubic stiffness k", ylabel="Peak displacement"
    )
    figure(OUTPUT, "fig7", fig)


def run():
    profiles, peaks, pairs = [], [], []
    for k in stiffness_grid():
        p, original, pair = peak_pair(k)
        peaks.append(original)
        pairs.append(pair)
        if k in SHOWN:
            print(
                f"Fig. 7    k={k:g}    ωγ={pair['omega']:.9f}    ωA1={pair['harmonic_omega']:.9f}",
                flush=True,
            )
            profiles.extend(frequency_response(p, pair))
    save(OUTPUT, "fig7_sweeps", profiles)
    save(OUTPUT, "fig7_peaks", peaks)
    save(OUTPUT, "fig7_backbone", pairs)
    plot(profiles, peaks, pairs)


if __name__ == "__main__":
    run()
