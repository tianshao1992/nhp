"""2-DOF contact under compensated preload / 预载补偿的摩擦接触与分离。

N = max(N₀ + k_y y, 0). Only y drives the normal reaction, so k_x and μ
affect x but leave the y equation unchanged. PeakSearch solves the forced
first-harmonic criterion of Petrov (2006), not a time-domain maximum.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from math import tau
from pathlib import Path

import numpy as np
import torch

from nhp import (
    FrequencySweep,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    NewtonSolver,
    PeakSearch,
)
from nhp.contact_stability import contact_modes
from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare, state_durations
from nhp.forces.events import closed_windows
from nhp.peak_search import PeakNotFound
from nhp.solver import SolverError
from nhp.sweep import SweepLimit
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv

WINDOW = (5.3, 12.4)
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


# 加密次峰出现、消失附近 / Resolve changes in the number of local maxima.
EXTRA = {"ky": (7.4, 7.5), "n0": (845, 846), "mu": (0.104, 0.105)}
TRACK = {axis: sorted((*values, *EXTRA.get(axis, ()))) for axis, values in GRID.items()}
RANGES = {axis: (values[0], values[-1]) for axis, values in TRACK.items()}
TARGETS = {
    "x_main": (0, 5.3, 8.6, 6.8),
    "x_local": (0, 9.0, 12.4, 10.45),
    "y_main": (1, 9.0, 12.4, 10.3),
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


def trace(axis, target, derivatives="analytic", *, values=None):
    """完整切片用逐工况复核。Explicit local samples use secant prediction."""
    if target not in TARGETS and not (axis == "mu" and target == "x_unstable"):
        raise ValueError(f"unknown peak family {target} for {axis}")
    if values is not None:
        values = tuple(values)
    # A single predicted frequency cannot select between coexisting local maxima.
    if (
        values is None
        or target == "x_unstable"
        or (axis == "ky" and any(v > 100 for v in values))
        or (axis == "mu" and target == "x_local" and any(v < 0.12 for v in values))
    ):
        grid = {axis: TRACK[axis] if values is None else values}
        _, rows = calculate(derivatives=derivatives, grid=grid)
        yield from (row for row in rows if row["target"] == target)
        return
    dof, lo, hi, seed = TARGETS[target]
    search = PeakSearch(sweep(lo, hi), dof=dof, step=0.01, check_step=1e-4)

    def factory(value):
        return build(**{axis: value}, derivatives=derivatives)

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
        left_amplitude=peak.left.amplitude,
        right_amplitude=peak.right.amplitude,
        reason=reason,
    )


def correct(model, dof, w, q, step=0.002, *, window=WINDOW):
    """Reuse every Fourier coefficient, including the mean and higher harmonics."""
    seed = torch.nn.functional.pad(q, (0, model.size - q.numel()))
    return PeakSearch(sweep(*window), dof=dof, step=step).solve(model, w, coefficients=seed)


def find_peaks(model, states, *, window=WINDOW):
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
                    peak = correct(model, dof, w, q, step, window=window)
                    if abs(peak.frequency - w) > 2 * dw or (peak.coefficients - q).norm() > 2 * dq:
                        raise PeakNotFound("correction left the candidate neighbourhood")
                    yield row | peak_info(model, peak), peak
                    break
                except FAILURES as error:
                    reason = str(error)
            else:
                fields = (
                    "omega_rad_s A1x A1y open_fraction A2y A3y windows sequence "
                    "growth residual slope left right left_amplitude right_amplitude"
                )
                yield (
                    row | dict(kind="unresolved", **dict.fromkeys(fields.split()), reason=reason),
                    None,
                )


def edge_seed(axis, value, w, derivatives, harmonics=10):
    """定频变参初值 / Continue the baseline at a fixed boundary frequency."""
    q = None
    steps = max(1, int(np.ceil(abs(value - BASE[axis]) / (5 if axis == "ky" else 10))))
    for v in np.linspace(BASE[axis], value, steps + 1):
        model = build(**{axis: v}, derivatives=derivatives, harmonics=harmonics)
        q = NewtonSolver(model, max_iter=80, max_err=1e-11).solve_w_X(w, X0=q)
    return q


def scan(axis, value, *, window=WINDOW, arc=0.065, harmonics=10, derivatives="analytic"):
    """One complete low-to-high sweep, retaining folds and unconfirmed maxima."""
    if axis not in GRID or not (0 < arc < np.inf and 0 < value < np.inf) or harmonics < 2:
        raise ValueError("select a contact parameter, positive value and arc, and H >= 2")
    model = build(**{axis: value}, harmonics=harmonics, derivatives=derivatives)
    config = replace(sweep(*window), arc_len=arc)
    steps = config.steps(model)
    # 缩弧长无法修复起点 Newton 失败。Only retry the initial equilibrium here.
    try:
        w, q, info = next(steps)
    except SolverError:
        seed = edge_seed(axis, value, window[0], derivatives, harmonics)
        steps = config.steps(model, initial=seed)
        w, q, info = next(steps)
    states = [(float(w), q, info.residual_norm)]
    for w, q, info in steps:
        states.append((float(w), q, info.residual_norm))
    path = [dict(omega_rad_s=w, **response(model, q), residual=r) for w, q, r in states]
    return path, list(find_peaks(model, states, window=window))


def _case(task):
    axis, value, arc, harmonics, derivatives, window = task
    torch.set_num_threads(1)
    for step in (arc, arc / 2):
        try:
            path, candidates = scan(
                axis, value, arc=step, harmonics=harmonics, derivatives=derivatives, window=window
            )
            return path, [row for row, _ in candidates], step, ""
        except (SolverError, SweepLimit, torch.linalg.LinAlgError) as error:
            reason = str(error)
    return [], [], step, reason


def sweep_grid(grid, window, *, jobs=1, arc=0.065, harmonics=10, derivatives="analytic"):
    """四组单参数扫描，共用基准 / Run the baseline once, retaining failed cases."""
    # The same physical baseline can occur in four different columns.
    cases = dict.fromkeys(
        ("kx", BASE["kx"]) if v == BASE[key] else (key, v)
        for key, values in grid.items()
        for v in values
    )
    tasks = [(key, v, arc, harmonics, derivatives, window) for key, v in cases]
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
    return paths, peaks, summary


def upper_branch(ky, derivatives="analytic", *, arc=0.065):
    """从频窗上界补回高幅支 / Follow k_y at fixed ω, then sweep back to the same edge."""
    lo, hi = WINDOW
    q = edge_seed("ky", ky, hi, derivatives)
    model = build(ky=ky, derivatives=derivatives)
    newton = NewtonSolver(model, max_iter=80, max_err=1e-11)

    states = []
    for w, x, info in replace(sweep(hi, lo), arc_len=arc).steps(model, initial=q):
        if states and w >= hi:
            # 折返后在边界精确校正，禁止把窗外点接入频响。
            edge = newton.solve_w_X(hi, X0=states[-1][1])
            states.append((hi, edge, newton.last_info.residual_norm))
            break
        states.append((float(w), x, info.residual_norm))
    else:
        raise RuntimeError(f"No return to the upper frequency boundary at ky={ky}")
    path = [dict(omega_rad_s=w, **response(model, x), residual=r) for w, x, r in states]
    return path, [r for r, _ in find_peaks(model, states)]


def loci(rows, grid=TRACK):
    """按参数和峰族连接驻点 / Follow each peak family, preserving missing cases."""
    indexed = {}
    for row in rows:
        if row["kind"] == "unresolved":
            raise PeakNotFound(f"Unconfirmed candidate: {row}")
        if row["dof"] == "y":
            target = "y_main"
        elif row["omega_rad_s"] < 9:
            target = "x_main"
        elif (row["growth"] or 0) > 0:
            target = "x_unstable"
        else:
            target = "x_local"
        key = (row["axis"], row["value"], target)
        if key in indexed:
            raise PeakNotFound(f"Ambiguous family {key}")
        indexed[key] = row

    if not rows:
        raise PeakNotFound("No local maximum in the selected frequency window")
    empty = dict.fromkeys(rows[0])
    for axis, values in grid.items():
        targets = [*TARGETS, "x_unstable"] if axis == "mu" else TARGETS
        for target in targets:
            segment, previous = 0, None
            for value in values:
                key = ("kx", BASE["kx"]) if value == BASE[axis] else (axis, value)
                point = indexed.get((*key, target))
                if point and previous is None:
                    segment += 1
                record = (point or empty) | dict(
                    axis=axis,
                    value=value,
                    target=target,
                    segment=segment if point else None,
                    status=point["kind"] if point else "no_peak",
                )
                record["left_slope"] = record.pop("left", None)
                record["right_slope"] = record.pop("right", None)
                yield record
                previous = point if point and point["kind"] == "stationary" else None


def complete(paths, rows, derivatives, *, grid=TRACK, arc=0.065):
    """补齐窗内多值解 / Recover arcs cut off by the upper frequency limit."""
    for row in rows:
        row["branch"] = "forward"
    for ky in grid.get("ky", ()):
        # At high k_y the ascending low-amplitude branch can hit the edge before
        # the first fold. A missing normal maximum signals the truncated arc.
        if ky <= BASE["ky"] or any(
            r["axis"] == "ky" and r["value"] == ky and r["dof"] == "y" for r in rows
        ):
            continue
        path, peaks = upper_branch(ky, derivatives, arc=arc)
        paths["ky", ky, "upper"] = path
        rows.extend(dict(axis="ky", value=ky, branch="upper", **r) for r in peaks)
    return list(loci(rows, grid))


def save(output, paths, peaks):
    write_csv(output / "peaks.csv", peaks)
    write_csv(
        output / "sweeps.csv",
        [
            dict(
                axis=key[0],
                value=key[1],
                branch=key[2] if len(key) > 2 else "forward",
                index=i,
                **row,
            )
            for key, path in paths.items()
            for i, row in enumerate(path)
        ],
    )


def calculate(output=None, derivatives="analytic", *, jobs=1, grid=TRACK):
    paths, rows, summary = sweep_grid(grid, WINDOW, jobs=jobs, derivatives=derivatives)
    if any(s["failure"] for s in summary):
        raise RuntimeError([s for s in summary if s["failure"]])
    peaks = complete(paths, rows, derivatives, grid=grid)
    if output is not None:
        save(output, paths, peaks)
    return paths, peaks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--derivatives", choices=("analytic", "ad"), default="analytic")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.output is None:
        args.output = result_dir(__file__, args.derivatives)
    torch.set_num_threads(1)
    paths, peaks = calculate(args.output, args.derivatives, jobs=args.jobs)
    Display.plot_contact_peaks(paths, peaks, path=args.output / "figure.png", show=not args.no_show)


if __name__ == "__main__":
    main()
