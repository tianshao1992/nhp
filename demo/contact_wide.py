"""算例 01 扩展 / Search both responses over the full connected branch.

Start with independent arc-length sweeps. A local maximum of a sampled
amplitude is only a seed. Do not impose a fixed number or ordering of peaks.
"""

from argparse import ArgumentParser
from csv import DictReader
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

from demo.contact_peaks import GRID, build, correct, peak_info, sweep_grid
from demo.contact_peaks import scan as scan_window
from nhp import NewtonSolver
from nhp.analysis.peak_search import PeakNotFound
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv

WINDOW = (3.0, 18.0)


def grazing_preload(ky=40):
    """全闭合线性解恰好触零 / N₀* = k_y max_ω A₁y on the closed branch."""
    return 250 * ky / np.sqrt(80 + ky - 0.04)


def scan(axis, value, *, arc=0.065, harmonics=10, derivatives="analytic"):
    """可选的低频扩展 / Use the same search with a separate frequency interval."""
    return scan_window(
        axis, value, window=WINDOW, arc=arc, harmonics=harmonics, derivatives=derivatives
    )


def calculate(output, *, jobs=1, arc=0.065, harmonics=10, derivatives="analytic"):
    paths, peaks, summary = sweep_grid(
        GRID, WINDOW, jobs=jobs, arc=arc, harmonics=harmonics, derivatives=derivatives
    )
    write_csv(output / "summary.csv", summary)
    write_csv(output / "peaks.csv", peaks)
    write_csv(
        output / "sweeps.csv",
        [dict(axis=a, value=v, **r) for (a, v), path in paths.items() for r in path],
    )
    return paths, peaks


def read_run(output):
    """加载本机频响与峰，保留弧长顺序 / Reload a completed run in continuation order."""

    def rows(name):
        with (Path(output) / name).open(encoding="utf8", newline="") as file:
            for row in DictReader(file):
                for key, value in row.items():
                    if key not in ("axis", "dof", "kind", "sequence", "reason", "failure"):
                        row[key] = float(value) if value else None
                yield row

    paths = {}
    summary = list(rows("summary.csv"))
    for r in summary:
        if r["failure"] or not r["points"]:
            raise RuntimeError(f"Incomplete sweep at {r['axis']}={r['value']}")
        paths[r["axis"], r["value"]] = []
    for r in rows("sweeps.csv"):
        paths[r["axis"], r["value"]].append(r)
    peaks = list(rows("peaks.csv"))
    if len(peaks) != sum(r["candidates"] for r in summary) or any(
        len(paths[r["axis"], r["value"]]) != r["points"] for r in summary
    ):
        raise ValueError("incomplete sweep or peak table")
    return paths, peaks


def compare(reference, repeat):
    """逐工况核对驻点 / Compare corrected peaks only, never adaptive mesh indices."""

    def ordered(run):
        paths, peaks = run
        if not peaks or any(p["kind"] != "stationary" for p in peaks):
            raise ValueError("comparison requires confirmed stationary peaks")
        return sorted(paths), sorted(peaks, key=lambda p: (*key(p), p["omega_rad_s"]))

    def key(p):
        return p["axis"], p["value"], p["dof"]

    cases, a = ordered(reference)
    other, b = ordered(repeat)
    if cases != other or list(map(key, a)) != list(map(key, b)):
        raise ValueError("different cases or peak counts by coordinate")
    pairs = list(zip(a, b, strict=True))
    for x, y in pairs:
        if abs(x["omega_rad_s"] - y["omega_rad_s"]) > 0.01 or x["windows"] != y["windows"]:
            raise ValueError(f"peak identity uncertain at {key(x)}")
        if np.sign(x["growth"] or 0) != np.sign(y["growth"] or 0):
            raise ValueError(f"growth classification changed at {key(x)}")
    return {
        k: float(max(abs(x[k] - y[k]) for x, y in pairs))
        for k in ("omega_rad_s", "A1x", "A1y", "open_fraction")
    }


def exchange(harmonics, seeds, *, window=WINDOW):
    """等高换峰 / Follow two distinct x peaks, solving A_low − A_high = 0."""
    pair = list(seeds)

    def difference(kx):
        model = build(kx=kx, harmonics=harmonics)
        for i, old in enumerate(pair):
            pair[i] = correct(model, 0, old.frequency, old.coefficients, window=window)
        low, high = pair
        if not (low.frequency < 9.5 < high.frequency and low.kind == high.kind == "stationary"):
            raise PeakNotFound("lost a peak family during equal-height correction")
        return low.amplitude - high.amplitude

    kx = brentq(difference, 105.0, 120.0, xtol=1e-8)
    defect = abs(difference(kx))
    low, high = pair
    return dict(
        H=harmonics,
        kx=kx,
        omega_low=low.frequency,
        omega_high=high.frequency,
        amplitude=low.amplitude,
        mismatch=defect,
    )


def refine():
    """用 H10 初值重求 H20/H40 / Check representative peaks and the exchange point."""
    checks, switches = [], []
    # Include the largest H10 → H20 changes in frequency, normal response and growth.
    cases = [
        ("kx", 120),
        ("kx", 130),
        ("kx", 160),
        ("mu", 0.02),
        ("n0", 10),
        ("n0", 913),
        ("ky", 10),
        ("ky", 180),
    ]
    for axis, value in cases:
        _, candidates = scan(axis, value)
        if (axis, value) == ("kx", 120):
            pair = [p for row, p in candidates if row["dof"] == "x" and p is not None]
            switches = [exchange(h, pair) for h in (10, 20, 40)]
        for row, seed in candidates:
            if seed is None:
                raise PeakNotFound(f"unresolved reference at {axis}={value}, index {row['index']}")
            for h in (10, 20, 40):
                problem = build(**{axis: value}, harmonics=h)
                peak = (
                    seed
                    if h == 10
                    else correct(
                        problem,
                        "xy".index(row["dof"]),
                        seed.frequency,
                        seed.coefficients,
                        window=WINDOW,
                    )
                )
                if abs(peak.frequency - seed.frequency) > 0.03:
                    raise PeakNotFound("refined peak changed frequency band")
                checks.append(
                    dict(
                        axis=axis,
                        value=value,
                        dof=row["dof"],
                        index=row["index"],
                        H=h,
                        **peak_info(problem, peak),
                    )
                )
    return checks, switches


def separation_bands():
    """小预载局部加密 / Resolve the two grazing bands on the fold-free H20 branch.

    Return the unclipped pressure. Negative values locate lift-off for plotting.
    The exact grazing boundaries are computed separately by the time-domain flow.
    """
    model = build(n0=10, harmonics=20)
    newton = NewtonSolver(model, max_iter=40, max_err=1e-12)
    # 从接触段中间开始一周，避免分离窗在相位零点被切开。
    phase = np.linspace(0.15, 1.15, 601)
    angles = 2 * np.pi * np.outer(np.arange(model.Nh), phase)
    basis = np.stack([np.cos(angles), np.sin(angles)], axis=1).reshape(-1, len(phase))
    for lo, hi in ((3.28, 3.40), (4.95, 5.14)):
        grid = np.linspace(lo, hi, 241)
        states, q = [], None
        for w in grid:
            q = newton.solve_w_X(w, X0=q)
            states.append(q.numpy().reshape(-1, 2, 2))
        coefficients = np.array(states)
        amplitudes = np.linalg.norm(coefficients[:, 1], axis=1)
        y = coefficients[:, :, :, 1].reshape(len(grid), -1) @ basis
        yield grid, amplitudes, phase, model.fn.n0 + model.fn.ky * y


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", choices=("analytic", "ad"), default="analytic")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--arc", type=float, default=0.065)
    parser.add_argument("--harmonics", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot-only", action="store_true", help="Read local sweep and peak CSVs")
    parser.add_argument(
        "--compare", type=Path, help="Directory of a reference run on the same grid"
    )
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Check selected H10, H20 and H40 peaks with analytic derivatives",
    )
    args = parser.parse_args()
    if args.jobs < 1 or not 0 < args.arc < np.inf or args.harmonics < 2:
        parser.error("require positive jobs and arc and at least two harmonics")
    torch.set_num_threads(1)
    suffix = "" if args.harmonics == 10 else f"_h{args.harmonics}"
    output = args.output or result_dir(__file__, args.derivatives + suffix)
    if args.plot_only:
        paths, peaks = read_run(output)
    else:
        paths, peaks = calculate(
            output,
            jobs=args.jobs,
            arc=args.arc,
            harmonics=args.harmonics,
            derivatives=args.derivatives,
        )
    if any(not curve for curve in paths.values()):
        raise RuntimeError(f"Incomplete sweep. Check {output / 'summary.csv'}")
    if args.refine:
        from demo.contact_boundary import grazing_points

        checks, switches = refine()
        write_csv(output / "orders.csv", checks)
        write_csv(output / "exchange.csv", switches)
        Display.plot_separation_bands(
            separation_bands(),
            checks,
            grazing_points(),
            path=output / "separation.png",
            show=not args.no_show,
        )
    Display.plot_contact_wide(paths, peaks, path=output / "wide.png", show=not args.no_show)
    Display.plot_contact_map(paths, peaks, path=output / "map.png", show=not args.no_show)
    if args.compare:
        print("Max absolute differences", compare(read_run(args.compare), (paths, peaks)))


if __name__ == "__main__":
    main()
