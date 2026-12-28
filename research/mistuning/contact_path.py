"""失谐叶冠的频率折点 / Frequency continuation on physical shroud ports."""

import argparse
from dataclasses import replace
from math import tau
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from nhp.continuation.section import (
    correct_section,
    first_return,
    locate_section,
    section_events,
    split_sections,
    trace_sections,
)
from nhp.forces import Friction
from nhp.forces.events import find_crossings
from papers.disk import ALPHA, BETA
from papers.mistuning import Ring, State, contact_blocks
from research.mistuning.contact import EO4, SCATTER, Structure
from research.mistuning.reduction import augment, ritz


def normal_trough(q, preload=0.5, kn=0.22):
    """Return phase and minimum signed trial pressure [rad, N] before clipping."""
    pairs = q[:, :, 1]
    orders = np.arange(len(pairs))
    slopes = orders[:, None] * np.column_stack([pairs[:, 1], -pairs[:, 0]])
    cuts, moving, _ = find_crossings(slopes, slip_rate=True)
    phases = np.r_[0.0, cuts[moving]]
    t = np.outer(phases, orders)
    values = np.cos(t) @ pairs[:, 0] + np.sin(t) @ pairs[:, 1]
    i = values.argmin()
    return float(phases[i]), float(preload + kn * values[i])


def port_modes(model, hz, blocks=4):
    """Rational Krylov basis at the undamped harmonic shift. Retain static flexibility for DC."""
    if blocks < 1 or not 0 <= hz < np.inf:
        raise ValueError("Invalid shift or block count")
    k, m = model.k, model.m
    factor = splu((k - (tau * hz) ** 2 * m).tocsc(), permc_spec="MMD_ATA")
    rhs = model.input.T.toarray()
    v = np.empty((len(rhs), 0))
    for _ in range(1 if not hz else blocks):
        prev = v.shape[1]
        v = augment(v, factor.solve(rhs), m)
        if v.shape[1] == prev:
            break
        rhs = m @ v[:, prev:]
    lam, v = ritz(v, k, m)
    return lam, model.output @ v, model.input @ v


def transfer(modes, hz, h):
    """Return the physical 24-port flexibility and derivative per Hz for harmonic h."""
    lam, left, right = modes
    w = tau * h * hz
    damp = ALPHA + BETA * lam
    a = 1 / (lam - w * w + 1j * w * damp)
    b = tau * h * (2 * w - 1j * damp) * a**2
    return np.stack([1e6 * (left * v) @ right.T for v in (a, b)]).reshape(2, 8, 3, 8, 3)


class ShroudBranch:
    """z=[q (μm), (f−f₀)/scale]. Use the original joint residual in each corrected plane."""

    def __init__(self, modes, *, preload=0.5, center=3260.0, scale=3.0):
        if (
            len(modes) < 4
            or not np.isfinite([preload, center, scale]).all()
            or min(preload, center, scale) <= 0
        ):
            raise ValueError("Expected at least three harmonics and positive physical scales")
        self.modes = modes
        self.shape = (8, len(modes), 2, 2)
        self.center = center
        self.scale = scale
        self.preload = np.full(8, preload)
        self.laws = [
            Friction((0, 1), kx=0.1, ky=0.22, n0=p, mu=0.3, integration="event")
            for p in self.preload
        ]

    def frequency(self, z):
        return self.center + z[-1] * self.scale

    def kernel(self, hz):
        return np.stack([transfer(m, hz, h) for h, m in enumerate(self.modes)], axis=1)

    def dense(self, z):
        """Control with the same real block matrices as a fixed-frequency solve."""
        q = z[:-1]
        g, dg = (Ring(k, drive=EO4) for k in self.kernel(self.frequency(z)))
        f, k, _ = contact_blocks(self.laws, q.reshape(self.shape))
        return q - g.q0 + g.g @ f, np.eye(len(q)) + g.g @ k, self.scale * (dg.g @ f - dg.q0)

    def linearize(self, z):
        """Apply only the nonzero blocks of G(h) and K(j) before expanding real rows."""
        q = z[:-1].reshape(self.shape)
        kernels = self.kernel(self.frequency(z))
        force, tangent, _ = contact_blocks(self.laws, q, stacked=True)

        # 输入 [接头, 阶次, cos/sin, 分量, 右端数]。常数项没有正弦分量。
        def complex_rows(values):
            a = values.reshape(*self.shape, -1)
            x = a[:, :, 0] - 1j * a[:, :, 1]
            x[:, 0] = a[:, 0, 0]
            return x

        def real_rows(x):
            x[:, 0].imag = 0
            return np.stack([x.real, -x.imag], axis=2)

        g = kernels[:, :, :, :2, :, :2]
        y = np.einsum("thiajb,jhb->tiha", g, complex_rows(force)[..., 0])
        y[:, :, 1] -= kernels[:, 1, :, :2, :, 2] @ EO4
        r, col = (real_rows(row).ravel() for row in y)
        # J_{ih,jk} = I_{ih,jk} + G_{ij}(h) K_j(h,k).
        j = np.einsum("hiajb,jhbl->ihajl", g[0], complex_rows(tangent))
        jac = real_rows(j).reshape(q.size, q.size)
        jac.flat[:: q.size + 1] += 1
        return z[:-1] + r, jac, self.scale * col

    @classmethod
    def build(cls, model, order=3, *, center=3260.0, blocks=4, **options):
        if not isinstance(order, (int, np.integer)) or order < 3 or blocks < 1:
            raise ValueError("Expected H≥3 and a positive block count")
        modes = [
            port_modes(model, center * h, blocks if h <= 3 else 2 * blocks)
            for h in range(order + 1)
        ]
        return cls(modes, center=center, **options)

    def seed(self, hz, normal=4.0, direction=1):
        """Seed the third-order equations, then lift without switching initial conditions."""
        kernel = self.kernel(hz)[0]
        ring = Ring(kernel[:4], drive=EO4)
        guess = ring.q0.reshape(ring.shape).copy()
        if normal is not None:
            guess[:, 1, 0, 1] = normal * EO4
        q = ring.solve(self.preload, guess).q
        return self.lift(q, hz, direction)

    def lift(self, q, hz, direction=1):
        """Raise the HB order in steps of two at one prescribed frequency."""
        kernel = self.kernel(hz)[0]
        if q.shape != (8, 4, 2, 2) or direction not in (-1, 1):
            raise ValueError("Expected an H3 shroud state and a signed direction")
        while q.shape[1] < len(kernel):
            count = min(q.shape[1] + 2, len(kernel))
            guess = np.pad(q, ((0, 0), (0, count - q.shape[1]), (0, 0), (0, 0)))
            q = Ring(kernel[:count], drive=EO4).solve(self.preload, guess).q
        z = np.r_[q.ravel(), (hz - self.center) / self.scale]
        unit = np.zeros_like(z)
        unit[-1] = direction
        return correct_section(self.linearize, z, unit)

    def follow(self, seed, done, *, step=1.0, limit=500):
        return trace_sections(self.linearize, seed, done, step=step, limit=limit)

    def path(self, family, *, step=0.175, limit=8000):
        """Two seeds at fixed preload. Stop at the window or an oriented return."""
        if family == "through":
            legs = []
            for sign, boundary in ((-1, 3200), (1, 3320)):
                seed = self.seed(3240, 0, sign)
                legs.append(
                    list(
                        self.follow(
                            seed,
                            lambda p: sign * (self.frequency(p.state) - boundary) >= 0,
                            step=step,
                            limit=limit,
                        )
                    )
                )
            return [replace(p, tangent=-p.tangent) for p in legs[0][:0:-1]] + legs[1]
        if family != "loop":
            raise ValueError("Choose through or loop")
        return self.closed_path(self.seed(3290, 4, -1), step=step, limit=limit)

    def closed_path(self, seed, *, step=0.175, limit=8000):
        points = []
        for point in self.follow(seed, lambda p: False, step=step, limit=limit):
            if not 3200 < self.frequency(point.state) < 3320:
                raise ArithmeticError("Left the band before closing")
            if points:
                hit = first_return(self.linearize, seed, points[-1], point, radius=1.6 * step)
                if hit is not None:
                    return [*points, hit]
            points.append(point)

    def split_grazing(self, points):
        """Insert crossings between intermittent opening and sustained contact."""

        def margins(point):
            q = point.state[:-1].reshape(self.shape)
            return [normal_trough(w, p)[1] for w, p in zip(q, self.preload, strict=True)]

        return split_sections(self.linearize, points, margins, tol=1e-10)

    def sections(self, points, frequencies):
        """Locate folds first, then cut each monotone piece at fixed frequencies."""
        events = {
            f: (lambda p, f=f: (self.frequency(p.state) - f) / self.scale) for f in frequencies
        }
        events["turn"] = lambda p: p.tangent[-1]
        hits = {key: [] for key in events}
        for key, point in section_events(self.linearize, points, events, tol=1e-9):
            if not any(np.linalg.norm(point.state - q.state) < 1e-6 for q in hits[key]):
                hits[key].append(point)
        return hits

    def verify(self, point, full):
        """Do not re-solve the contact equation. Insert this state in the full FE balance."""
        if abs(self.frequency(point.state) - full.hz) > 1e-7:
            raise ValueError("Full solve and section must use the same frequency")
        q = point.state[:-1].reshape(self.shape)
        f, _, _ = contact_blocks(self.laws, q)
        ring = Ring(full.kernel)
        err = np.max(abs(q.ravel() - ring.q0 + ring.g @ f))
        force = f.reshape(self.shape)[:, 1]
        amplitude = abs(ring.y0 - ring.output @ (force[:, 0] - 1j * force[:, 1]).ravel())
        return full.verify(State(q, amplitude, None, err), self.preload)

    def first_fold(self, *, step=0.7):
        """Bracket the first frequency maximum on the 3240 Hz positive-normal seed."""
        points = list(self.follow(self.seed(3240.0), lambda s: s.tangent[-1] <= 0, step=step))
        turn = locate_section(
            self.linearize, points[-2], points[-1], lambda p: p.tangent[-1], tol=1e-8
        )
        return points[:-1], turn, points[-1]


def adjacent_roots(model, hz=3258.92, order=3):
    """Return two distinct coefficient arrays straddling one fold at the same frequency."""
    if not 3257.5 <= hz < 3260.0:
        raise ValueError("Only use this local section on [3257.5,3260) Hz")
    branch = ShroudBranch.build(model, order)
    before, turn, after = branch.first_fold()

    def event(point):
        return (branch.frequency(point.state) - hz) / branch.scale

    if event(turn) <= 1e-9:
        raise ArithmeticError("Requested section reaches or exceeds the local fold")
    left = next(point for point in reversed(before) if event(point) <= 0)
    right = next(
        point
        for point in branch.follow(after, lambda p: event(p) <= 0, step=0.3, limit=30)
        if event(point) <= 0
    )
    roots = []
    for pair in ((left, turn), (turn, right)):
        point = locate_section(branch.linearize, *pair, event, tol=1e-9)
        roots.append(point.state[:-1].reshape(branch.shape))
    if np.linalg.norm(roots[0] - roots[1]) < 1e-6:
        raise ArithmeticError("The two intersections were not resolved")
    return tuple(roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--family", choices=("loop", "through"), default="loop")
    family.add_argument("--trial", type=int, help="Close a loop from a fixed-frequency multistart")
    parser.add_argument("--seed-hz", type=float, default=3228.0)
    parser.add_argument("--reverse", action="store_true", help="Reverse the search from a trial")
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--step", type=float, default=0.175)
    parser.add_argument("--limit", type=int, default=8000)
    parser.add_argument(
        "--hz", nargs="+", type=float, default=[3225, 3236.33, 3240, 3250, 3260, 3290]
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--split-grazing",
        action="store_true",
        help="Cut at changes of contact before locating folds",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    if not all(3200 < f < 3320 for f in args.hz):
        parser.error("Use sections inside (3200,3320) Hz")
    model = Structure(SCATTER)
    branch = ShroudBranch.build(model, args.order)
    if args.trial is None:
        if args.reverse or args.seed_hz != 3228.0:
            parser.error("--reverse and --seed-hz require --trial")
        points = branch.path(args.family, step=args.step, limit=args.limit)
    else:
        from research.mistuning.contact_starts import trial

        q = trial(model.condense(args.seed_hz, 3), args.trial)
        seed = branch.lift(q, args.seed_hz, -1 if args.reverse else 1)
        points = branch.closed_path(seed, step=args.step, limit=args.limit)
    print(args.family, "points", len(points), "max residual", max(p.residual for p in points))
    if args.family == "loop":
        print("closure", np.linalg.norm(points[0].state - points[-1].state))
    if args.split_grazing:
        points = branch.split_grazing(points)
        print("points including grazing", len(points), flush=True)
    hits = branch.sections(points, args.hz)
    print("sections", {key: len(pts) for key, pts in hits.items()}, flush=True)
    for key, pts in hits.items():
        full = None
        for pt in pts:
            f = branch.frequency(pt.state)
            print(key, f, "||q|| [µm]", np.linalg.norm(pt.state[:-1]), flush=True)
            if args.verify:
                if full is None or key == "turn":
                    full = model.condense(f if key == "turn" else key, args.order)
                r = branch.verify(pt, full)
                print(
                    "FE residual, work error, max axial [µm], max open fraction",
                    r.relative_residual,
                    r.work_error,
                    r.state.amplitude.max(),
                    r.separation.max(),
                    flush=True,
                )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            np.savez(
                file,
                points=[p.state for p in points],
                tangents=[p.tangent for p in points],
                **{str(key): [p.state for p in pts] for key, pts in hits.items()},
            )


if __name__ == "__main__":
    main()
