"""周期分离的法向稳定边界 / Target normal Floquet growth during periodic lift-off.

Petrov & Ewins (2003), Fig. 8 with preload compensation. Apply the target
growth condition of GT2018-76545 to the independent normal block only.
"""

from argparse import ArgumentParser
from math import tau
from pathlib import Path

import numpy as np

from demo.contact_peaks import build
from examples.stability_support import checked_root, wave
from nhp import FrequencySweep
from nhp.forces.auto.gap import contact_intervals
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv


def segment(stiffness, w, phase, duration, bias, initial):
    """精确仿射流 / z'' + 0.4 z' + stiffness z = 100 sin(ωt + φ) + bias."""
    d = 0.2
    wn = np.sqrt(stiffness - d**2)
    c, s = np.cos(wn * duration), np.sin(wn * duration) / wn
    phi = np.stack([c + d * s, s, -stiffness * s, c - d * s], axis=-1)
    phi = np.exp(-d * duration)[..., None, None] * phi.reshape(*np.shape(duration), 2, 2)
    response = -100j / (stiffness - w**2 + 0.4j * w)

    def particular(angle):
        z = response * np.exp(1j * angle)
        return np.stack([z.real + bias / stiffness, -w * z.imag], axis=-1)

    state = particular(phase + w * duration) + phi @ (initial - particular(phase))
    return state, phi


def cycle(x, n0, ky, samples=None):
    """z = y + N₀/kᵧ. Both intervals have the same offset, continuous at z = 0."""
    w, phase, speed, angle = x
    bias = (80 + ky) * n0 / ky
    t1, t2 = angle / w, (tau - angle) / w
    if samples:
        t1, t2 = np.linspace(0, t1, samples), np.linspace(0, t2, samples)
    closed, a = segment(80 + ky, w, phase, t1, bias, [0, speed])
    end = closed[-1] if samples else closed
    opened, b = segment(80, w, phase + angle, t2, bias, end)
    if samples:
        return closed, opened
    # 两侧加速度连续，事件跳跃矩阵为 I。No force jump at release or impact.
    return np.array([closed[0] / 10, opened[0] / 10, (opened[1] - speed) / 100]), b @ a


def boundary(seed, n0=300, ky=40, target=0):
    """联立三项闭合条件和目标乘子 / Match R = 0, det(Φ − exp(σ T) I) = 0."""

    def residual(x):
        closure, phi = cycle(x, n0, ky)
        return np.r_[closure, np.linalg.det(phi - np.exp(target * tau / x[0]) * np.eye(2))]

    x, defect = checked_root(residual, seed, tol=1e-8)
    return x, diagnostics(x, n0, ky, defect, target)


def diagnostics(x, n0, ky, defect, target=None):
    w, phase, speed, angle = x
    if not (0 < angle < tau and w > 0 and speed > 0):
        raise RuntimeError(f"Invalid contact or period: {x}")
    closed, opened = cycle(x, n0, ky, 1025)
    if closed[-1, 1] >= 0 or closed[:, 0].min() < -1e-6 or opened[:, 0].max() > 1e-6:
        raise RuntimeError(f"Extra crossing or grazing: {x}")
    _, phi = cycle(x, n0, ky)
    growth = np.log(np.max(np.abs(np.linalg.eigvals(phi)))) * w / tau
    if target is not None and abs(growth - target) > 1e-7:
        raise RuntimeError("Target exponent is not dominant")
    peak = max(np.abs(closed[:, 0] - n0 / ky).max(), np.abs(opened[:, 0] - n0 / ky).max())
    return dict(
        n0=n0,
        ky=ky,
        omega=w,
        phase=phase,
        speed=speed,
        y_abs=peak,
        open_fraction=1 - angle / tau,
        growth=growth,
        defect=defect,
    )


def reference():
    """式 (36) 两自由度扫频 / H10 event HB gives phase seeds only."""
    p = build()
    sweep = FrequencySweep(
        9.9,
        10.58,
        arc_len=0.012,
        weight=0.05,
        weight_w=0.1,
        endpoints=True,
        max_iter=25,
        max_step=30,
        newton_options=dict(max_iter=50, max_err=1e-11),
    )
    rows = []
    for freq, coeff, info in sweep.steps(p):
        y = coeff.reshape(-1, 2, 2)[:, :, 1]
        windows = contact_intervals(y, gap=-7.5).numpy()
        angle = np.sum(windows[:, 1] - windows[:, 0])
        if angle >= tau - 1e-9:
            continue
        if len(windows) != 1 and not (
            len(windows) == 2 and windows[0, 0] == 0 and windows[-1, 1] == tau
        ):
            raise RuntimeError("Expected one contact and one open interval")
        phase = windows[-1, 0]
        speed = float(freq) * wave(y, phase, 1)
        x0 = np.array([float(freq), phase, speed, angle])

        def residual(x):
            return np.r_[cycle(x, 300, 40)[0], x[1] - phase]

        # Fix the excitation phase at recontact, not ω, so the two folds are regular.
        x, defect = checked_root(residual, x0, 1e-9)
        rows.append(
            dict(
                hb_omega=float(freq),
                hb_residual=info.residual_norm,
                **diagnostics(x, 300, 40, defect),
            )
        )
    return rows


def grid(response):
    """从增长率变号处出发 / Continue each family first in kᵧ, then in N₀."""
    changes = np.flatnonzero(np.diff([r["growth"] > 0 for r in response]))
    if len(changes) != 2:
        raise RuntimeError("Expected two sign changes in the normal growth rate")
    rows = []
    for family, i in zip(("short", "long"), changes):
        row = response[i]
        seed = [row["omega"], row["phase"], row["speed"], tau * (1 - row["open_fraction"])]
        base, _ = boundary(seed)
        for target in (-0.1, 0, 0.1):
            ref, _ = boundary(base, target=target)
            for ky in range(40, 101, 5):
                ref, _ = boundary(ref, ky=ky, target=target)
                for preloads in (range(300, 219, -10), range(310, 481, 10)):
                    trial = ref
                    for n0 in preloads:
                        trial, row = boundary(trial, n0, ky, target)
                        rows.append(dict(branch=family, target=target, **row))
    return rows


def intervals(rows):
    """Group the two neutral points for each (N₀, ky), retaining their branch labels.

    仅给出两折点之间的频带。稳定性针对各自分支，不给整个频率贴上稳定性标签。
    """
    neutral = {(r["n0"], r["ky"], r["branch"]): r["omega"] for r in rows if r["target"] == 0}
    for n0, ky in sorted({(n, k) for n, k, _ in neutral}):
        lower, upper = neutral[n0, ky, "long"], neutral[n0, ky, "short"]
        if upper <= lower:
            raise RuntimeError("fold branches crossed")
        yield dict(n0=n0, ky=ky, omega_lower=lower, omega_upper=upper, width=upper - lower)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=result_dir(__file__))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    response = reference()
    rows = grid(response)
    print(f"Separated responses: {len(response)}, normal boundaries: {len(rows)}")
    print(f"Max target error {max(abs(r['growth'] - r['target']) for r in rows):.2e}")
    for r in rows:
        if r["target"] == 0 and r["ky"] == 40 and r["n0"] == 300:
            print(f"ω={r['omega']:.9f} rad/s, separation={r['open_fraction']:.3%}")
    write_csv(args.output / "response.csv", response)
    write_csv(args.output / "boundaries.csv", rows)
    write_csv(args.output / "intervals.csv", list(intervals(rows)))
    Display.plot_contact_boundary(
        response, rows, path=args.output / "figure.png", show=not args.no_show
    )


if __name__ == "__main__":
    main()
