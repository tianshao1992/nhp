"""入滑过渡层 / Resolve a tangent jump using two continuous nonlinear trajectories."""

import argparse
from copy import copy
from math import tau

import numpy as np

from nhp.analysis.jenkins_cycle import SwitchError

from . import jenkins_budget as budget


def union(windows):
    """Indices of the outer endpoints of overlapping windows."""
    result = []
    for lo, hi in sorted(windows.tolist()):
        if result and lo <= result[-1][1]:
            result[-1][1] = max(hi, result[-1][1])
        else:
            result.append([lo, hi])
    return np.array(result)


class Jumps:
    """Use the same clock for both solutions, matching events per point."""

    def __init__(self, launch, phase, velocity):
        if launch.r != 0 or launch.frozen or not np.isrealobj(velocity):
            raise ValueError("Require a real 0/4 perturbation with pressure feedback")
        s = self.system = copy(launch.system)
        arc = launch._arc(phase)
        self.state = arc.state(phase)
        self.mask = np.zeros(s.m, bool)
        self.mask[arc.active] = True
        self.upper = launch.upper
        self.weight = launch.model.weights(launch.hz, 2) / s.law.kt
        self.kick = np.zeros(s.size)
        self.kick[s.n : 2 * s.n] = velocity
        records = []

        def record(incoming, radial, limit, jump):
            j, u = incoming.entry
            speed = incoming.state(incoming.stop)[s.n : 2 * s.n]
            lam = (u @ s.elastic[j] - s.limit[j]) @ speed
            records.append((j, (limit - radial) / lam, jump, radial, limit, u))

        work = budget.balance(launch, phase, velocity, on_entry=record)
        if not records:
            raise SwitchError("No slip entries")
        # Stable sort preserves the event sequence within each point.
        self.point, self.slope, self.jump, self.before, self.after, self.direction = map(
            np.array, zip(*sorted(records, key=lambda x: x[0]), strict=True)
        )
        self.change = work.change
        s.phase += phase

    def check(self, step, *, samples=4096, rtol=1e-12, steps=128):
        """Finite-width ramps between separately located slip entries, no tangent solve."""
        if not 0 < step < np.inf or type(samples) is not int or samples < 1:
            raise ValueError("Require a positive perturbation and sample count")
        s = self.system

        def solve(sign, grid=None):
            return s.run(
                self.state + sign * step * self.kick,
                tangent=False,
                initial_sliding=self.mask,
                trace_at=grid,
                rtol=rtol,
                steps=steps,
            )

        def entries(path):
            events = sorted((j, t) for t, j, on in path.events if on)
            if not np.array_equal([j for j, _ in events], self.point):
                raise SwitchError("Slip count changed")
            return np.array([t for _, t in events])

        reference = solve(0)
        if reference.error > 1e-8:
            raise SwitchError("Unclosed reference orbit")
        minus, plus = [entries(solve(sign)) for sign in [-1, 1]]
        widths = abs(plus - minus)
        times = np.sort(np.column_stack([minus, plus]), axis=1)
        center = entries(reference)
        grid = np.unique(np.r_[times.ravel(), center])
        windows = np.searchsorted(grid, times)
        lo, hi = windows.T
        a, b = solve(-1, grid), solve(1, grid)
        if not np.array_equal(entries(a), minus) or not np.array_equal(entries(b), plus):
            raise SwitchError("Replay changed the switching phases")
        delta = (b.trace - a.trace) / (2 * step)
        energy = np.linalg.norm(delta @ self.upper.T, axis=1) ** 2

        def force(ix):
            x = delta[ix, : s.n]
            c = delta[ix, 2 * s.n :].reshape(-1, s.m, 2)[np.arange(len(ix)), self.point]
            return (s.elastic[self.point] @ x[..., None])[..., 0] + c

        measured = self.weight[self.point] * np.sum(force(hi) ** 2 - force(lo) ** 2, axis=1)
        # At the unperturbed entry a centred difference sees half of each side.
        radial = np.sum(self.direction * force(np.searchsorted(grid, center)), axis=1)
        left, right = union(windows).T
        total = np.sum(energy[right] - energy[left])
        hits = np.count_nonzero(
            np.ceil(grid[lo] * samples / tau) <= np.floor(grid[hi] * samples / tau)
        )
        scale = np.linalg.norm(self.upper @ (b.end - a.end) / (2 * step)) ** 2
        sides = [
            np.linalg.norm(self.upper @ (p.end - reference.end) / step) ** 2 - 1 for p in [a, b]
        ]
        return dict(
            width=max(widths),
            hits=hits,
            groups=len(left),
            time_error=max(abs((plus - minus) / (2 * step) - self.slope)),
            point_error=max(abs(measured - self.jump)),
            before_error=max(abs(radial - self.before)),
            after_error=max(abs(radial - self.after)),
            mean_error=max(abs(radial - (self.before + self.after) / 2)),
            local=measured.sum(),
            naive=np.sum(energy[hi] - energy[lo]),
            merged=total,
            change=scale - 1,
            low=min(sides),
            high=max(sides),
            min_normal=min(a.min_normal, b.min_normal),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--divisions", type=int, default=0)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--relative", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--rtol", type=float, default=1e-12)
    args = parser.parse_args()
    impulse = budget.impulse
    model = impulse.ring.modes(args.count, args.divisions)
    system, shot, _ = impulse.base.solve(model.nominal)
    paths = impulse.ring.arcs(system, shot)
    launch = impulse.Impulse(model, system, paths, impulse.base.HZ, 0)
    peak = launch.refine(launch.sweep(args.samples))
    test = Jumps(launch, peak.phase, peak.velocity)
    unit = np.linalg.norm(test.state[system.n : 2 * system.n])
    print(
        f"phase={peak.phase:.10g} speed={unit:.10g} entries={len(test.jump)} "
        f"max_slope={max(abs(test.slope)):.10g} max_jump={max(abs(test.jump)):.10g} "
        f"sum={sum(test.jump):.10g} change={test.change:.10g} "
        f"half_jump={max(abs(test.after - test.before)) / 2:.10g} positive={sum(test.jump > 0)}"
    )
    failed = 0
    for relative in args.relative:
        try:
            result = test.check(unit * relative, steps=args.steps, rtol=args.rtol)
        except SwitchError as exc:
            print(relative, "unresolved", exc)
            failed += 1
            continue
        print(relative, " ".join(f"{k}={v:.10g}" for k, v in result.items()))
    if failed:
        raise SystemExit(f"{failed} perturbation(s) changed the contact sequence or section")


if __name__ == "__main__":
    main()
