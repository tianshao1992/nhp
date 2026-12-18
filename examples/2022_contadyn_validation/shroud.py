"""GT2022-82040 的独立数值对照 / Drive sweep on a tuned NDCSI4 H8 disc.

法向 DC 是相邻叶冠面积平均相对压缩量的周期均值。The axial observable is the
single-blade area mean at EO4. Neither quantity represents a rig point measurement.
"""

from math import tau

import numpy as np
from scipy.optimize import brentq

from examples.shroud.model import problem
from examples.shroud.response import amplitude, contact, solve
from nhp.forces.analytic.fourier import basis
from nhp.forces.events import find_crossings

PAPER = "2022_contadyn_validation"
HZ = 2800.0
PRELOAD = 0.105
KN = 0.22  # N/µm


def minimum(normal):
    """在 Fourier 极值相位取最小值 / Include every stationary phase, even near grazing."""
    phases, _, _ = find_crossings(normal)
    return np.min(basis(phases, len(normal)) @ normal.ravel())


def point(drive, p=PRELOAD, seed=None):
    """接触时压缩为正 / N = [p + k_n d_n]₊. A negative trial force measures opening."""
    if p <= 0:
        raise ValueError("Gap normalization requires a positive static compression p / KN")
    hb = problem(p, drive=drive, h=5, eo=4, kn=KN)
    q = solve(hb, HZ, seed)
    normal = q.numpy().reshape(-1, 2, 2)[:, :, 1]
    margin = p + KN * minimum(normal)
    gap = max(0.0, -margin / KN)
    state = contact(hb, q)
    residual = hb.equilibrium(q, hb.scalar(tau * HZ), False)[0].abs().max().item()
    if not residual < 1e-7 or (abs(margin) > 1e-9 and (margin < 0) != (state["open"] > 0)):
        raise ArithmeticError("Check HB convergence and the normal contact intervals")
    return q, dict(
        hz=HZ,
        p_N=p,
        drive_N=drive,
        axial_um=amplitude(q) / 2,
        normal_dc_um=normal[0, 0],
        normal_mean_N=p + hb.aft.get_vector()[0, 1].item(),
        min_trial_N=margin,
        peak_gap_um=gap,
        gap_to_compression=gap / (p / KN),
        residual_N=residual,
        **state,
    )


def onset(p=PRELOAD):
    """反复求解并定位擦边 / Locate minθ(p + k_n d_n) = 0 before clipping the normal force."""
    return brentq(lambda f: point(f, p)[1]["min_trial_N"], 0.8, 1.3, xtol=1e-10)


def sweep(p=PRELOAD):
    """激励递增，切换前后加密 / Resolve both sides of lift-off on the same local branch."""
    critical = onset(p)
    grid = np.unique(np.r_[5:20:5, 20:40, 40:100:5, 100:3001:50, 940:1161:10]) / 1000
    drives = np.sort(np.r_[grid, critical - 1e-4, critical + np.geomspace(1e-4, 0.01, 7)])
    q, rows = None, []
    for drive in drives:
        q, row = point(drive, p, q)
        if (drive > critical) != (row["open"] > 0):
            raise ArithmeticError("Inconsistent lift-off threshold along the drive sweep")
        rows.append(row)
    return critical, rows


def main():
    from examples.shroud.output import COLORS, plot, save, table

    fig, axes = plot(2, 3, width=14)
    fig.suptitle(
        "Tuned eight-blade disc    /    EO4 at 2800 Hz    •    DC and five harmonics"
        "    •    Relative motion at one shroud joint",
        weight="bold",
    )
    amp, loss, states, near, dc, gap = axes.flat
    rows, thresholds = [], []
    for i, scale in enumerate((1.0, 0.95, 1.05)):
        p = PRELOAD * scale
        critical, data = sweep(p)
        # 同时缩放预压和外力时，位移同比缩放 / Both forces scale, onset scales with preload.
        if i:
            np.testing.assert_allclose(critical, scale * thresholds[0]["onset_N"], rtol=1e-7)
        rows.extend(data)
        thresholds.append(
            dict(p_N=p, onset_N=critical, max_open_fraction=max(r["open"] for r in data))
        )
        print(
            f"Preload {p:g} N, lift-off {critical:.8f} N, "
            f"maximum open time {thresholds[-1]['max_open_fraction']:.2%}"
        )
        x = np.array([r["drive_N"] for r in data])
        label = f"{p:g} N"
        if i == 0:
            fractions = np.array([[r[name] for r in data] for name in ("stick", "slip", "open")])
            states.stackplot(
                x,
                100 * fractions,
                labels=["Stick", "Slip", "Open"],
                colors=[COLORS[0], COLORS[2], COLORS[1]],
                alpha=0.82,
            )
            states.set(
                xscale="log",
                xlim=(x[0], x[-1]),
                ylim=(0, 100),
                title=f"Nominal preload {p:g} N",
                ylabel="Time in each state (%)",
            )
            states.legend(loc="lower left", ncols=3, fontsize=8)
        for ax, key, factor, title, ylabel in [
            (amp, "axial_um", 1, "Blade axial fundamental", "Area-mean amplitude (µm)"),
            (loss, "loss_uJ", 1, "Friction loss per joint", "Energy per cycle (µJ)"),
            (near, "open", 100, "Lift-off onset", "Open time (%)"),
            (dc, "normal_dc_um", 1000, "Relative normal DC", "Mean compression change (nm)"),
            (gap, "gap_to_compression", 1, "Maximum separation", "Peak gap / static compression"),
        ]:
            ax.plot(
                x,
                [factor * r[key] for r in data],
                ("-", "--", "-.")[i],
                color=COLORS[i],
                lw=2 if i == 0 else 1.5,
                label=label,
            )
            ax.set(title=title, ylabel=ylabel)
        near.axvline(critical, lw=1, ls=":", color=COLORS[i])
    near.set(xlim=(0.94, 1.2), ylim=(-0.5, 23))
    near.legend(title="Preload", frameon=False)
    for ax in axes.flat:
        ax.set_xlabel("Axial drive per blade (N)")
    table(PAPER, "drive", rows)
    table(PAPER, "onset", thresholds)
    save(PAPER, "drive", fig)


if __name__ == "__main__":
    main()
