"""2-DOF contact under compensated preload / 预载补偿的摩擦接触与分离。

N = max(N₀ + k_y y, 0). Only y drives the normal reaction, so k_x and μ
affect x but leave the y equation unchanged. PeakSearch solves the forced
first-harmonic criterion of Petrov (2006), not a time-domain maximum.
"""

from argparse import ArgumentParser
from math import tau
from pathlib import Path

import numpy as np
import torch

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model, PeakSearch
from nhp.forces import Friction
from nhp.forces.events import closed_windows
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv

# 独立单参切片 / Only the selected parameter varies; midpoints share the same model.
RANGES = {"kx": (20, 40), "ky": (30, 50), "n0": (220, 380), "mu": (0.22, 0.38)}
TARGETS = {
    "x_main": (0, 5.3, 8.6, 6.8),
    "x_local": (0, 9.7, 11.3, 10.45),
    "y_main": (1, 9.7, 11.3, 10.3),
}


def build(*, kx=30.0, ky=40.0, n0=300.0, mu=0.3, harmonics=10, derivatives="analytic"):
    """Petrov & Ewins (2003), Fig. 8, balanced variant / 法向内力已减去初压。"""
    model = Model(K=[[40, 0], [0, 80]], C=[[0.4, 0], [0, 0.4]], M=[[1, 0], [0, 1]])
    load = HarmonicLoad((0, 1), sine=100)
    force = Friction((0, 1), kx=kx, ky=ky, n0=n0, mu=mu, integration="event")
    return HarmonicBalance(model, load, force, HBConfig(harmonics, 512, derivatives))


def open_fraction(problem, q):
    """分离时间占比 / Fraction of a cycle with N = max(N₀ + k_y y, 0) = 0."""
    force = problem.fn
    normal = force.ky * q.detach().cpu().numpy().reshape(-1, 2, 2)[:, :, 1]
    normal[0, 0] += force.n0
    windows, _ = closed_windows(normal)
    return 1 - sum(b - a for a, b in windows) / tau


def sweep(lo, hi):
    """保留法向软化折返 / Continue through both folds of the normal response."""
    return FrequencySweep(
        lo,
        hi,
        arc_len=0.095,
        weight=0.2,
        weight_w=1 / 6,
        endpoints=True,
        min_step=2e-12,
        max_iter=32,
        max_step=40,
        max_err=1e-11,
        newton_options=dict(max_iter=80, max_err=1e-11),
    )


def response(problem, q):
    x, y = np.linalg.norm(q.detach().cpu().numpy().reshape(-1, 2, 2)[1], axis=0)
    return dict(A1x=x, A1y=y, open_fraction=open_fraction(problem, q))


def branch(axis, value, derivatives="analytic"):
    problem = build(**{axis: value}, derivatives=derivatives)
    for idx, (w, q, info) in enumerate(sweep(5.3, 12.4).steps(problem)):
        yield dict(
            axis=axis,
            value=value,
            index=idx,
            omega_rad_s=float(w),
            **response(problem, q),
            residual=info.residual_norm,
        )


def trace(axis, target, derivatives="analytic", *, values=None):
    """基频受迫峰 / Correct d(A₁²/2)/dω = 0; retain gaps and corner candidates."""
    dof, lo, hi, seed = TARGETS[target]
    search = PeakSearch(sweep(lo, hi), dof=dof, step=0.01, check_step=1e-4)

    def factory(value):
        return build(**{axis: value}, derivatives=derivatives)

    if values is None:
        values = np.linspace(*RANGES[axis], 17)
    for point in search.trace(factory, values, seed, max_jump=0.08):
        p = point.peak
        row = dict(
            axis=axis,
            value=point.parameter,
            target=target,
            segment=point.segment,
            status=point.status,
            restarted=point.restarted,
        )
        # 未验证点保留空值，禁止跨段连线 / Never fill missing peaks with sweep samples.
        if p is None:
            yield row | dict.fromkeys(
                "kind omega_rad_s A1x A1y open_fraction residual slope left_slope right_slope left_amplitude right_amplitude".split()
            )
        else:
            yield row | dict(
                kind=p.kind,
                omega_rad_s=p.frequency,
                **response(factory(point.parameter), p.coefficients),
                residual=p.residual,
                slope=p.slope,
                left_slope=p.left.slope,
                right_slope=p.right.slope,
                left_amplitude=p.left.amplitude,
                right_amplitude=p.right.amplitude,
            )


def calculate(output, derivatives="analytic"):
    peaks = []
    paths = {}
    for axis in RANGES:
        for target in TARGETS:
            rows = list(trace(axis, target, derivatives))
            peaks.extend(rows)
            print(
                axis,
                target,
                sum(bool(p["kind"]) for p in rows),
                "peaks,",
                sum(p["restarted"] for p in rows),
                "restarts",
                flush=True,
            )
    write_csv(output / "peaks.csv", peaks)
    # 基准工况共用一条频响 / Store the common baseline just once as (kx,30).
    for axis, limits in RANGES.items():
        for index, value in enumerate(np.linspace(*limits, 3)):
            if index == 1 and axis != "kx":
                continue
            curve = list(branch(axis, value, derivatives))
            paths[axis, value] = curve
            print(axis, value, len(curve), "continuation points", flush=True)
    write_csv(output / "sweeps.csv", [row for path in paths.values() for row in path])
    return paths, peaks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--derivatives", choices=("analytic", "ad"), default="analytic")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = result_dir(__file__, args.derivatives)
    torch.set_num_threads(1)
    paths, peaks = calculate(args.output, args.derivatives)
    Display.plot_contact_peaks(paths, peaks, path=args.output / "figure.png", show=not args.no_show)


if __name__ == "__main__":
    main()
