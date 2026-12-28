"""细看两个双折点窗口 / Resolve short reversing segments near loss of contact."""

import argparse
from dataclasses import dataclass
from math import tau

import numpy as np

from nhp.continuation.section import correct_section, locate_section, section_events, split_sections
from research.mistuning.contact import SCATTER, Structure
from research.mistuning.contact_path import ShroudBranch, normal_trough, port_modes


@dataclass(frozen=True)
class Window:
    entry: float
    target: float
    exit: float
    passage: int
    joint: int  # one-based

    @property
    def direction(self):
        return np.sign(self.exit - self.entry)


WINDOWS = {
    "narrow": Window(3236.38, 3236.34, 3236.30, 3, 7),
    "corner": Window(3259.81, 3259.8345, 3259.86, 2, 8),
}


def minimum_normal(q, preload=0.5, kn=0.22):
    """最小试算法向力，N。Clipping to zero first would lose the sign at grazing."""
    return normal_trough(q, preload, kn)[1]


def approach(branch, window):
    """At H3 select an oriented passage from 3290 Hz, not just the nearest root."""

    def event(point):
        return window.direction * (branch.frequency(point.state) - window.entry)

    seed = branch.seed(3290.0, 4, -1)
    count = 0
    left = seed
    for right in branch.follow(seed, lambda p: False, step=0.175, limit=2400):
        if event(left) < 0 <= event(right):
            count += 1
            if count == window.passage:
                return locate_section(branch.linearize, left, right, event, tol=1e-9)
        left = right


def refine(branch, entry, step, window, *, split=True):
    """Lift a section, retaining the orientation even when the turn moves with H."""

    def pad(a):
        v = np.zeros(branch.shape)
        v[:, :4] = a[:-1].reshape(8, 4, 2, 2)
        return np.r_[v.ravel(), a[-1]]

    def done(p):
        return window.direction * (branch.frequency(p.state) - window.exit) >= 0

    def margin(p):
        return minimum_normal(p.state[:-1].reshape(branch.shape)[window.joint - 1])

    seed = correct_section(branch.linearize, pad(entry.state), pad(entry.tangent))
    points = list(branch.follow(seed, done, step=step, limit=int(2 / step) + 1))
    if split:
        points = split_sections(branch.linearize, points, margin)
    events = {
        "fold": lambda p: p.tangent[-1],
        "grazing": margin,
        "cut": lambda p: branch.frequency(p.state) - window.target,
    }
    return list(section_events(branch.linearize, points, events, tol=1e-9))


def slice_events(model, orders, *, step=0.02, window="narrow", split=True):
    """Yield (H, branch, ordered labeled sections) for independent checks."""
    if not orders or min(orders) < 3 or not 0 < step <= 0.05:
        raise ValueError("Use H>=3 and an arc step in (0,0.05]")
    config = WINDOWS[window]
    base = ShroudBranch.build(model)
    entry = approach(base, config)
    modes = list(base.modes)
    for h in orders:
        while len(modes) <= h:
            modes.append(port_modes(model, len(modes) * config.target, 6))
        branch = ShroudBranch(modes[: h + 1])
        yield h, branch, refine(branch, entry, step, config, split=split)


def study(model, orders, *, step=0.02, verify=False, window="narrow", split=True):
    i = WINDOWS[window].joint - 1
    for h, branch, events in slice_events(model, orders, step=step, window=window, split=split):
        print("H", h, f"event, Hz, coefficient norm [µm], minimum trial N{i + 1} [N]", flush=True)
        for label, pt in events:
            q = pt.state[:-1].reshape(branch.shape)
            f = branch.frequency(pt.state)
            print(label, f, np.linalg.norm(q), minimum_normal(q[i]), flush=True)
            if verify:
                full = model.condense(f, h)
                check = branch.verify(pt, full)
                print(
                    "FE, work, opening [rad]",
                    check.relative_residual,
                    check.work_error,
                    tau * check.separation[i],
                    flush=True,
                )
        cuts = [pt.state[:-1].reshape(branch.shape) for name, pt in events if name == "cut"]
        yield h, cuts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", nargs="+", type=int, default=[3, 5, 15, 31, 47])
    parser.add_argument("--step", type=float, default=0.02)
    parser.add_argument("--window", choices=WINDOWS, default="narrow")
    parser.add_argument("--no-split", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for h, roots in study(
        Structure(SCATTER),
        args.orders,
        step=args.step,
        verify=args.verify,
        window=args.window,
        split=not args.no_split,
    ):
        print(h, "local crossings", len(roots))
