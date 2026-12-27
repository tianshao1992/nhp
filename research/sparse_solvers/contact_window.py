"""目标刚度在局部峰的哪一侧？ / Screen fixed targets against moving harmonic maxima."""

import argparse
from dataclasses import dataclass, replace
from math import exp, isfinite, log

from nhp.analysis.contact_order import _rotations
from nhp.fem import ContactHarmonics
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, correct
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_survey import describe, transfer_arcs
from research.sparse_solvers.contact_validation import FAILURES, locate
from research.sparse_solvers.run import record

OFFSETS = (0.00035, 0.0001, 0.000015)


@dataclass(frozen=True)
class Level:
    order: int
    maximum: float
    modes: tuple[str, ...]


def classify(history, k):
    """Return the target's side and an empirical band. This is not an error bound.

    要求最近三阶完整、接触次序一致，避免振荡偏差相消。低于峰值仍需另行求根。
    """
    if not isfinite(k) or k <= 0:
        raise ValueError("Require a finite positive target")
    unknown = "unresolved", None, None
    if len(history) < 3 or history[-1].order < 255:
        return unknown
    tail = history[-3:]
    for i, step in enumerate(tail):
        if (
            step.order != tail[-1].order - 32 * (2 - i)
            or not 0 < step.maximum < float("inf")
            or not step.modes
            or next(_rotations(step.modes, tail[-1].modes), None) is None
        ):
            return unknown
    a, b, c = [log(step.maximum) for step in tail]
    radius = max(abs(b - a), abs(c - b), 1e-8)
    lo, hi = exp(min(a, b, c) - radius), exp(max(a, b, c) + radius)
    side = "below" if k < lo else "above" if k > hi else "unresolved"
    return side, lo, hi


def screen(folder, case, *, targets=None, ceiling=319):
    """Freeze the requested stiffnesses, then follow the peak even across a lost pair.

    No shooting solution enters the screen. Save each order, including reversals of
    earlier decisions. A failed trace is different from a peak below its target.
    """
    if case.order != 95 or ceiling < 255 or (ceiling - 159) % 32:
        raise ValueError("Use H95, then H159 + 32j up to at least H255")
    if targets is not None:
        targets = tuple(targets)
        if (
            not targets
            or len(set(targets)) != len(targets)
            or not all(0 < k < float("inf") for k in targets)
        ):
            raise ValueError("Need distinct positive finite targets")
    model = ContactHarmonics(*chain(4))
    try:
        arcs, fine, peak, _ = locate(model, case, (177.83, 2500), 900)
    except FAILURES as exc:
        # 还没有 H159 峰，不能凭空给出刚度或失败阶次。
        requests = [(k, None) for k in targets] if targets else [(None, x) for x in OFFSETS]
        write_csv(
            folder / "screen.csv",
            [
                dict(
                    order=None,
                    k=k,
                    side="unresolved",
                    lower=None,
                    upper=None,
                    error=str(exc),
                    offset=x,
                )
                for k, x in requests
            ],
        )
        raise
    if targets is None:
        targets = tuple(peak.k * (1 - x) for x in OFFSETS)
    write_csv(folder / "targets.csv", [dict(k=k, initial_peak=peak.k) for k in targets])
    history, turns, rows = [], [], []
    orders = range(191, ceiling + 1, 32)
    paths = transfer_arcs(model, fine, arcs[-1][1], orders)
    for h in (159, *orders):
        try:
            level, points = next(paths)
            tip = next(p for p in points if p.turn)
            detail = describe(level, tip)
            field = correct(model, level.law(tip.k), h, tip.d, omega=case.omega, verify_only=True)
            turns.append(dict(**detail, field=field.field_residual))
            write_csv(folder / "turns.csv", turns)
            history.append(Level(h, tip.k, tuple(detail["modes"].split())))
        except FAILURES as exc:
            for k in targets:
                rows.append(
                    dict(order=h, k=k, side="unresolved", lower=None, upper=None, error=str(exc))
                )
            write_csv(folder / "screen.csv", rows)
            raise
        for k in targets:
            side, lo, hi = classify(history, k)
            rows.append(dict(order=h, k=k, side=side, lower=lo, upper=hi, error=""))
        write_csv(folder / "screen.csv", rows)
    return rows[-len(targets) :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omega", type=float, default=1.4)
    parser.add_argument("--preload", type=float, default=0.15)
    parser.add_argument("--targets", nargs="+", type=float)
    parser.add_argument("--ceiling", type=int, default=319)
    args = parser.parse_args()
    case = replace(CASES[31], order=95, omega=args.omega, preload=args.preload, step=3e-4)
    with record("window", vars(args)) as folder:
        for row in screen(folder, case, targets=args.targets, ceiling=args.ceiling):
            print(row)


if __name__ == "__main__":
    main()
