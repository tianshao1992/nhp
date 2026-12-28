"""施加速度扰动的相位 / A velocity kick at an arbitrary phase of the EO4 cycle."""

import argparse
from dataclasses import dataclass, replace
from math import tau

import numpy as np
from scipy.linalg import cholesky, svd
from scipy.optimize import brentq

from nhp.analysis.jenkins_cycle import SwitchError

from . import jenkins_modes as base
from . import jenkins_ring as ring


@dataclass(frozen=True)
class Pulse:
    phase: float
    gain: float
    slope: float
    velocity: np.ndarray
    sliding: int


class Impulse:
    """Changing the cut uses two products. No inverse across a rank-losing switch."""

    def __init__(self, model, system, paths, hz, r, *, frozen=False):
        self.model, self.system, self.paths = model, system, paths
        self.hz, self.r = hz, r
        self.frozen = frozen
        self.block = model.block(r, hz, system.law)
        self.upper = cholesky(ring.metric(self.block, model.weights(hz, 2)))
        if frozen:
            self.block.limit.fill(0.0)
        self.n = self.block.n

    def _arc(self, phase):
        if not 0 <= phase < tau:
            raise ValueError("Use a phase in [0,2π)")
        for arc in self.paths:
            if abs(arc.stop - phase) < 1e-9:
                raise SwitchError("Move the impulse away from a switch")
            if arc.stop > phase:
                return arc
        raise SwitchError("Incomplete nominal orbit")

    def transfer(self, start, end):
        """Clip the nominal arcs to [start,end]. Apply each entry projection exactly once."""
        if not 0 <= start <= end <= tau:
            raise ValueError("Invalid transfer interval")
        if start == end:
            return np.eye(self.block.size, dtype=self.upper.dtype)
        paths = [
            replace(
                a,
                start=max(a.start, start),
                stop=min(a.stop, end),
                entry=a.entry if a.stop <= end else None,
            )
            for a in self.paths
            if a.stop > start and a.start < end
        ]
        return ring.transport(self.system, paths, self.block)

    def generator(self, arc, phase):
        """Local tangent A(θ), using the real sliding directions."""
        v = self.block
        a = v.linear.copy()
        ix = arc.active
        if len(ix):
            s = self.system
            z = arc.state(phase)
            trial = s.trial(z)[1][ix]
            speed = s.elastic[ix] @ z[s.n : 2 * s.n]
            length = np.linalg.norm(trial, axis=1)
            u = trial / length[:, None]
            lam = (u * speed).sum(axis=1) - s.limit[ix] @ z[s.n : 2 * s.n]
            v.slide(a, np.eye(v.size, dtype=a.dtype), ix, length, u, speed, lam)
        return a

    def evaluate(self, phase, flow):
        """σ' = Re(lᴴ U [A,Φ] V r) for a simple leading singular value."""
        arc = self._arc(phase)
        n = self.n
        kick = flow[:, n : 2 * n]
        left, values, right = svd(self.upper @ kick, full_matrices=False)
        velocity = right[0].conj()
        slope = np.nan
        if len(values) == 1 or values[0] - values[1] > 1e-8:
            a = self.generator(arc, phase)
            rate = a @ (kick @ velocity) - flow @ (a[:, n : 2 * n] @ velocity)
            slope = np.vdot(left[:, 0], self.upper @ rate).real
        return Pulse(phase, values[0], slope, velocity, len(arc.active))

    def sweep(self, samples):
        """P(θ)=F(θ,0) F(2π,θ). Store the prefix products and accumulate the suffixes."""
        if type(samples) is not int or samples < 8 or samples % 2:
            raise ValueError("Use an even phase count of at least 8")
        cuts = np.arange(samples + 1) * tau / samples
        cuts[-1] = tau
        eye = np.eye(self.block.size, dtype=self.upper.dtype)
        forward = [eye]
        steps = []
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            steps.append(self.transfer(a, b))
            forward.append(steps[-1] @ forward[-1])
        back = eye
        result = []
        for i in reversed(range(samples)):
            back = back @ steps[i]
            result.append(self.evaluate(cuts[i], forward[i] @ back))
        return result[::-1]

    def refine(self, points):
        """Find a local maximum near the highest sampled value in the first half period."""
        highest = max(points[: len(points) // 2], key=lambda p: p.gain)
        t = highest.phase
        arc = self._arc(t)
        width = tau / len(points)
        a, b = max(t - width, arc.start + 2e-9), min(t + width, arc.stop - 2e-9)
        if not a < t < b:
            raise SwitchError("No two-sided interior bracket")
        bridge = self.transfer(0.0, a) @ self.transfer(b, tau)

        def at(theta):
            flow = self.transfer(a, theta) @ bridge @ self.transfer(theta, b)
            return self.evaluate(theta, flow)

        if not at(a).slope > 0 > at(b).slope:
            raise SwitchError("No smooth peak bracket within this arc")
        root = brentq(lambda x: at(x).slope, a, b, xtol=1e-11)
        result = at(root)
        if not abs(result.slope) < 1e-8 or result.gain < highest.gain - 1e-9:
            raise SwitchError("Unresolved phase optimum")
        return result


def audit(study, peak, *, step=1e-5, newmark_steps=()):
    """Replay a real ND0/4 kick. A motion with other spatial orders needs a full ring."""
    if study.r != 0 or study.frozen or study.n < 4:
        raise ValueError("Use the real 0/4 subspace")
    if not 0 < step < np.inf:
        raise ValueError("Require a positive perturbation")
    t = peak.phase
    arc = study._arc(t)
    state = arc.state(t)
    s = study.model.nominal.cycle(study.hz, study.system.law, study.system.phase + t)
    mask = np.zeros(s.m, bool)
    mask[arc.active] = True
    before, after = study.transfer(0.0, t), study.transfer(t, tau)
    flow = before @ after
    response = flow[:, s.n : 2 * s.n]

    def measure(x):
        return np.linalg.norm(study.upper @ x)

    mode = np.eye(s.n)[s.n // 2 + 1]
    drive = s.force / np.linalg.norm(s.force)

    def check(velocity, run):
        delta = np.zeros(s.size)
        delta[s.n : 2 * s.n] = step * velocity
        diff = (run(state + delta) - run(state - delta)) / (2 * step)
        return measure(diff), np.max(abs(diff - response @ velocity))

    def nonlinear(y):
        return s.run(y, tangent=False, initial_sliding=mask, rtol=1e-12, steps=128).end

    nominal = np.max(abs(nonlinear(state) - state))
    data = dict(
        phase=t,
        gain=peak.gain,
        rank=np.linalg.matrix_rank(before, tol=1e-9),
        size=s.size,
        sliding=peak.sliding,
        nominal=nominal,
        ND4_mode2_energy=abs(mode @ peak.velocity) ** 2,
    )
    for key, direction in [("best", peak.velocity), ("mode2", mode), ("drive", drive)]:
        gain, error = check(direction, nonlinear)
        data[key] = gain
        data[key + "_error"] = error
    if (
        nominal > 1e-8
        or abs(data["best"] - peak.gain) > 1e-6
        or max(data[k + "_error"] for k in ("best", "drive", "mode2")) > 1e-6
    ):
        raise SwitchError("Nonlinear impulse validation failed")
    for samples in newmark_steps:
        gain, error = check(peak.velocity, lambda y: base.newmark(s, y, samples))
        data[f"newmark_{samples}"] = gain
        data[f"error_{samples}"] = error
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, nargs="+", default=[6], help="Modes per order")
    parser.add_argument(
        "--samples", type=int, nargs="+", default=[64], help="Impulse phases per period"
    )
    parser.add_argument("--divisions", type=int, default=0)
    parser.add_argument("--orders", action="store_true", help="Also sample the three other pairs")
    parser.add_argument("--audit", action="store_true", help="Replay the corrected 0/4 impulse")
    args = parser.parse_args()
    full = ring.modes(max(args.count), args.divisions)
    for count in args.count:
        model = full.truncate(count)
        system, shot, _ = base.solve(model.nominal)
        paths = ring.arcs(system, shot)
        for r in range(4 if args.orders else 1):
            study = Impulse(model, system, paths, base.HZ, r)
            for samples in args.samples:
                points = study.sweep(samples)
                gains = np.array([p.gain for p in points])
                if np.max(abs(gains - np.roll(gains, samples // 2))) > 1e-7:
                    raise SwitchError("Half-period symmetry failed")
                top = max(points[: samples // 2], key=lambda p: p.gain)
                print(
                    f"m={count} {r}/{r + 4} samples={samples} start={points[0].gain:.10f} "
                    f"highest_sample={top.gain:.10f} phase={top.phase:.10f}"
                )
                if r == 0:
                    peak = study.refine(points)
                    print(
                        f"local_peak={peak.gain:.10f} phase={peak.phase:.10f} slope={peak.slope:.3g}"
                    )
            if args.audit and r == 0:
                data = audit(study, peak, newmark_steps=[512, 2048, 8192])
                frozen = Impulse(model, system, paths, base.HZ, r, frozen=True)
                t = peak.phase
                flow = frozen.transfer(0.0, t) @ frozen.transfer(t, tau)
                data["frozen"] = frozen.evaluate(t, flow).gain
                print(" ".join(f"{k}={v:.12g}" for k, v in data.items()))


if __name__ == "__main__":
    main()
