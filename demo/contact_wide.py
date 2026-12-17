"""算例 01 扩展 / Search both responses over the full connected branch.

Start with independent arc-length sweeps. A local maximum of a sampled
amplitude is only a seed. Do not impose a fixed number or ordering of peaks.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from csv import DictReader
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

from demo.contact_peaks import build, response, sweep
from nhp import NewtonSolver, PeakSearch
from nhp.contact_stability import contact_modes
from nhp.forces.analytic.friction import prepare, state_durations
from nhp.peak_search import PeakNotFound
from nhp.solver import SolverError
from nhp.sweep import SweepLimit
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv

WINDOW = (3.0, 18.0)
# fmt: off
GRID = {
    "kx": (2, 3, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60,
           70, 80, 90, 100, 105, 110, 115, 120, 130, 140, 150, 160),
    "ky": (5, 10, 11, 12, 15, 20, 23, 24, 30, 35, 40, 45, 50, 60, 70, 80, 100, 120, 140, 160, 180),
    "n0": (10, 20, 40, 60, 100, 150, 160, 180, 220, 260, 300, 340, 380,
           450, 500, 600, 700, 730, 740, 800, 850, 900, 913, 920, 1000, 1200),
    "mu": (0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20,
           0.22, 0.26, 0.30, 0.34, 0.38, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
}
# fmt: on
BASE = dict(kx=30, ky=40, n0=300, mu=0.3)
FAILURES = (PeakNotFound, SolverError, torch.linalg.LinAlgError)


def grazing_preload(ky=40):
    """全闭合线性解恰好触零 / N₀* = k_y max_ω A₁y on the closed branch."""
    return 250 * ky / np.sqrt(80 + ky - 0.04)


def peak_info(model, peak):
    """Return the contact sequence and the leading growth rate when defined."""
    q = peak.coefficients
    normal = q.reshape(-1, 2, 2)[:, :, 1]
    panels = state_durations(prepare(model.fn, q.numpy().reshape(-1, 2, 2), model.config.samples))
    states = [name for name, _, _ in panels]
    growth = None
    if peak.kind != "stationary":
        reason = "nonsmooth peak"
    elif all(name == "elastic" for name in states):
        reason = "permanently stuck slider"
    else:
        try:
            modes, _, _ = contact_modes(model, peak.frequency, q)
            growth = max(float(roots.real.max()) for roots, _ in modes)
            reason = ""
        except (ValueError, np.linalg.LinAlgError) as error:
            reason = str(error)
    return dict(
        kind=peak.kind,
        omega_rad_s=peak.frequency,
        **response(model, q),
        A2y=float(normal[2].norm()),
        A3y=float(normal[3].norm()) if len(normal) > 3 else None,
        windows=states.count("open"),
        sequence="/".join(states),
        growth=growth,
        residual=peak.residual,
        slope=peak.slope,
        left=peak.left.slope,
        right=peak.right.slope,
        reason=reason,
    )


def correct(model, dof, w, q, step=0.002):
    """Reuse every Fourier coefficient, including the mean and higher harmonics."""
    seed = torch.nn.functional.pad(q, (0, model.size - q.numel()))
    return PeakSearch(sweep(*WINDOW), dof=dof, step=step).solve(model, w, coefficients=seed)


def find_peaks(model, states):
    """按弧长找种子，拒绝跳支 / Verify peaks locally, rejecting distant corrections."""
    amplitudes = np.array([q.reshape(-1, 2, 2)[1].norm(dim=0).numpy() for _, q, _ in states])
    for dof, values in enumerate(amplitudes.T):
        for i in np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] > values[2:])) + 1:
            w, q, _ = states[i]
            adjacent = [states[i - 1], states[i + 1]]
            dw = max(abs(a - w) for a, _, _ in adjacent)
            dq = max(float((b - q).norm()) for _, b, _ in adjacent)
            row = dict(dof="xy"[dof], index=i, seed=w)
            reason = ""
            for step in (0.002, 0.0002):
                try:
                    peak = correct(model, dof, w, q, step)
                    if abs(peak.frequency - w) > 2 * dw or (peak.coefficients - q).norm() > 2 * dq:
                        raise PeakNotFound("correction left the candidate neighbourhood")
                    yield row | peak_info(model, peak), peak
                    break
                except FAILURES as error:
                    reason = str(error)
            else:
                fields = (
                    "omega_rad_s A1x A1y open_fraction A2y A3y windows sequence "
                    "growth residual slope left right"
                )
                yield (
                    row | dict(kind="unresolved", **dict.fromkeys(fields.split()), reason=reason),
                    None,
                )


def scan(axis, value, *, arc=0.065, harmonics=10, derivatives="analytic"):
    """One complete low-to-high sweep, retaining folds and unconfirmed maxima."""
    if axis not in GRID or not (0 < arc < np.inf and 0 < value < np.inf) or harmonics < 2:
        raise ValueError("select a contact parameter, positive value and arc, and H >= 2")
    model = build(**{axis: value}, harmonics=harmonics, derivatives=derivatives)
    states = []
    for w, q, info in replace(sweep(*WINDOW), arc_len=arc).steps(model):
        states.append((float(w), q, info.residual_norm))
    path = [dict(omega_rad_s=w, **response(model, q), residual=r) for w, q, r in states]
    return path, list(find_peaks(model, states))


def _case(task):
    axis, value, arc, harmonics, derivatives = task
    torch.set_num_threads(1)
    for step in (arc, arc / 2):
        try:
            path, candidates = scan(
                axis, value, arc=step, harmonics=harmonics, derivatives=derivatives
            )
            return path, [row for row, _ in candidates], step, ""
        except (SolverError, SweepLimit, torch.linalg.LinAlgError) as error:
            reason = str(error)
    return [], [], step, reason


def calculate(output, *, jobs=1, arc=0.065, harmonics=10, derivatives="analytic"):
    """四组单参数扫描，共用基准 / Run the baseline once, retaining failed cases."""
    tasks = [
        (key, v, arc, harmonics, derivatives)
        for key, grid in GRID.items()
        for v in grid
        if key == "kx" or v != BASE[key]
    ]
    paths, peaks, summary = {}, [], []
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext() as pool:
        results = pool.map(_case, tasks) if pool else map(_case, tasks)
        for task, (path, rows, step, error) in zip(tasks, results, strict=True):
            axis, value = task[:2]
            case = dict(axis=axis, value=value)
            paths[axis, value] = path
            peaks.extend(case | row for row in rows)
            turns = np.diff(np.sign(np.diff([r["omega_rad_s"] for r in path])))
            summary.append(
                case
                | dict(
                    H=harmonics,
                    arc=step,
                    points=len(path),
                    folds=np.count_nonzero(turns),
                    candidates=len(rows),
                    unresolved=sum(r["kind"] == "unresolved" for r in rows),
                    failure=error,
                )
            )
            print(*summary[-1].values(), flush=True)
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


def exchange(harmonics, seeds):
    """等高换峰 / Follow two distinct x peaks, solving A_low − A_high = 0."""
    pair = list(seeds)

    def difference(kx):
        model = build(kx=kx, harmonics=harmonics)
        for i, old in enumerate(pair):
            pair[i] = correct(model, 0, old.frequency, old.coefficients)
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
                    else correct(problem, "xy".index(row["dof"]), seed.frequency, seed.coefficients)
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
