"""回线识别再预测 / Synthetic Jenkins calibration and an independently solved EO4 response."""

import numpy as np
import torch

from nhp.forces import Friction
from papers.disk import problem
from papers.response import amplitude, contact, locate, trace

PAPER = "2012_friction_measurement"


def loop(preload, mu, kt, stroke=12.0):
    """无噪声等法载校准 / Calibrate at constant load and a prescribed axial jump in µm."""
    x = stroke * np.cos(np.linspace(0, 2 * np.pi, 513))
    u = torch.from_numpy(np.stack((x[:-1], np.zeros(512))))
    law = Friction((0, 1), kx=kt, ky=0.22, n0=preload, mu=mu)
    shear = law.get_f(u, None, None)[0].numpy()
    return x, np.r_[shear, shear[0]]


def identify(x, shear, preload):
    """Use flat sliding intervals and interior elastic slopes on a noiseless loop."""
    if preload <= 0 or not np.isfinite(preload):
        raise ValueError("Need positive normal force")
    dx, df = np.diff(x), np.diff(shear)
    moving = abs(dx) > 1e-10
    flat = moving & (abs(df) < 1e-11)
    if not np.any(flat & (dx > 0)) or not np.any(flat & (dx < 0)):
        raise ValueError("Both slip plateaux are required to identify friction")
    limit = np.median(abs(shear[1:][flat]))
    stick = moving & (np.maximum(abs(shear[1:]), abs(shear[:-1])) < limit - 1e-11)
    if not np.any(stick):
        raise ValueError("The elastic slope is unobservable")
    kt = dx[stick] @ df[stick] / (dx[stick] @ dx[stick])
    if kt <= 0:
        raise ValueError("Need a positive elastic slope")
    return limit / preload, kt


def main():
    from papers.output import COLORS, plot, save, table

    p = 0.90
    x, shear = loop(p, 0.74, 0.12)
    mu, kt = identify(x, shear, p)
    np.testing.assert_allclose([mu, kt], [0.74, 0.12], atol=1e-12, rtol=0)
    table(PAPER, "loop", [dict(jump_um=u, shear_N=t) for u, t in zip(x, shear)])
    fig, (ax, frf) = plot()
    curves, peaks = [], []
    cases = (("Nominal", 0.66, 0.10), ("Fit μ", mu, 0.10), ("Fit μ and k", mu, kt))
    for (case, friction, stiffness), color in zip(cases, COLORS):
        ax.plot(*loop(p, friction, stiffness), label=case, color=color)
        hb = problem(p, mu=friction, kt=stiffness)
        branch = trace(hb, 2600, 2940, step=2.5)
        hz, q = locate(hb, branch)
        peak = dict(
            case=case,
            preload_N=p,
            mu=friction,
            kt_N_um=stiffness,
            Hz=hz,
            axial_um=amplitude(q) / 2,
            **contact(hb, q),
        )
        peaks.append(peak)
        data = [dict(case=case, Hz=f, axial_um=amplitude(u) / 2) for f, u in branch]
        curves.extend(data)
        frf.plot([r["Hz"] for r in data], [r["axial_um"] for r in data], color=color)
        frf.scatter(hz, peak["axial_um"], color=color, edgecolors="white", zorder=5)
        print(case, peak)
    ax.set(
        title="Synthetic calibration   /   constant 0.9 N",
        xlabel="Axial jump (µm)",
        ylabel="Shear (N)",
    )
    ax.legend(fontsize=8)
    frf.set(
        title="EO4   /   varying normal force",
        xlabel="Frequency (Hz)",
        ylabel="Axial amplitude (µm)",
    )
    table(PAPER, "identification", peaks)
    table(PAPER, "frf", curves)
    save(PAPER, "identification", fig)


if __name__ == "__main__":
    main()
