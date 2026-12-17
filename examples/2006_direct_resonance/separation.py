"""Fig. 4. Continue forced-response peaks as the excitation amplitude changes."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from examples.peak_support import damper, frequency_sweep, save
from nhp import PeakSearch

OUTPUT = Path(__file__).with_name("results")
DRIVES = (10, 50, 100, 200, 400)
# Each frequency window isolates one resonance family, not a global maximum.
WINDOWS = {
    "max_x": ((5.0, 10.0), (3.1, 4.1), (2.05, 2.65)),
    "harmonic": ((5.0, 10.0), (3.1, 4.5), (2.05, 3.0)),
}
SEEDS = {"max_x": (8.49, 3.71, 2.58), "harmonic": (8.43, 4.21, 2.79)}


def problem(drive):
    return damper(loss=True, drive=drive, variation=320)


def search(order, observable):
    """窗和步长属于算例 / The three windows and their scales belong to Fig. 4."""
    lo, hi = WINDOWS[observable][order - 1]
    return PeakSearch(
        frequency_sweep(lo, hi, ds=0.006),
        harmonic=order if observable == "harmonic" else None,
        step=0.012 if order == 1 else 0.004,
    )


def peak_row(drive, order, observable, peak):
    return dict(
        drive=drive,
        order=order,
        observable=observable,
        omega=peak.frequency,
        amplitude=peak.amplitude,
        kind=peak.kind,
        residual=peak.residual,
        slope=peak.slope,
        left_slope=peak.left.slope,
        right_slope=peak.right.slope,
        left_amplitude=peak.left.amplitude,
        right_amplitude=peak.right.amplitude,
    )


def correct_peak(drive, order, observable, prediction, seed=None):
    peak = search(order, observable).solve(problem(drive), prediction, coefficients=seed)
    return peak_row(drive, order, observable, peak), peak.coefficients


def trace(family):
    observable, order = family
    # 在接触模式变化处加密 / Refine near changes of contact mode.
    dense = {1: range(25, 111, 2), 2: range(162, 187), 3: range(187, 215)}
    grid = set(range(10, 401, 5)).union(dense[order])
    if order == 2 and observable == "max_x":
        grid.update(range(106, 117))
    initial = SEEDS[observable][order - 1]
    steps = search(order, observable).trace(
        problem, sorted(grid), initial, max_jump=0.18 if order == 1 else 0.065
    )
    rows, log = [], []
    for point in steps:
        log.append(
            dict(
                drive=point.parameter,
                order=order,
                observable=observable,
                status=point.status,
                restarted=point.restarted,
                segment=point.segment,
            )
        )
        if point.peak is not None:
            row = peak_row(point.parameter, order, observable, point.peak)
            rows.append(dict(**row, segment=point.segment))
    print(observable, order, len(rows), "peaks", flush=True)
    return rows, log


def solve():
    families = [(obs, h) for obs in WINDOWS for h in (1, 2, 3)]
    with ProcessPoolExecutor(max_workers=3) as workers:
        curves, logs = zip(*workers.map(trace, families))
    rows = [row for curve in curves for row in curve]
    save(OUTPUT, "fig4_backbone", rows)
    save(OUTPUT, "fig4_tracking", [row for log in logs for row in log])
    return rows


if __name__ == "__main__":
    solve()
