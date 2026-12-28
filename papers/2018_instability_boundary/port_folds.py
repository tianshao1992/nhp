"""用真实载荷和切线校正局部柔度 / EO4 phase continuation with few dynamic FE right-hand sides."""

import argparse
from dataclasses import replace
from math import tau

import numpy as np

from nhp.fem.directional import directional_receptance
from nhp.forces.jenkins import Law
from nhp.harmonic.jenkins import phasors
from papers.disk import Joint, factor, geometry, modes
from papers.output import table
from papers.shroud import Anchor, Case, interpolate, recover, sectors, surface

from . import distributed_folds as branch
from .mesh_folds import PAPER, P


def local(model, hz, points, action, *, tangent=True):
    """Share one port map among all seeds at this frequency. The static response is exact."""
    bal = model.balance(hz)
    data = []
    for p in points:
        system = bal.linearize(p.q)
        data.append((system.reaction, 1.0))
        if tangent:
            change = system.force_jacobian @ p.tangent[:-1]
            data.append((phasors(change.reshape(p.q.shape)), 0.0))

    base = interpolate(model.base, model.modes, model.ref, hz)
    count = 0
    for h in range(1, len(base)):
        columns = [np.r_[-(model.surf.lift @ f[h].ravel()), (h == 1) * drive] for f, drive in data]
        base[h], n = directional_receptance(
            base[h], np.column_stack(columns), lambda u: action(h, u)
        )
        count += n
    return replace(model, base=base, ref=hz), count


def anchor(frames, solver, model, hz, points, compare):
    """Solve the requested dynamic load block, optionally also every unit load."""

    def apply(h, directions):
        frame = frames[h % 2]
        b = frame.ports
        with factor(frame.dynamic(tau * h * hz), solver) as solve:
            return 1e6 * (b @ solve(b.T @ directions))

    reduced, count = local(model, hz, points, apply)
    full = single = None
    if compare:
        base = [model.base[0]]
        for h in range(1, len(model.base)):
            base.append(frames[h % 2].direct(tau * h * hz, solver))
        full = replace(model, base=base, ref=hz)
        single, _ = local(model, hz, points, lambda h, u: base[h] @ u, tangent=False)
    return reduced, count, full, single


def deltas(q, full, single):
    """One-column and two-column errors against independently recomputed full-port states."""
    return dict(
        load_delta_um=np.max(abs(full - single)),
        tangent_delta_um=np.max(abs(full - q)),
    )


def roots(frames, solver, model, seeds, compare):
    """定频牛顿迭代 / No singular phase section at the three reference crossings."""
    hz = model.ref
    reduced, count, full, single = anchor(frames, solver, model, hz, seeds, compare)

    def solve(source, seed):
        bal = source.balance(hz)
        q = seed.q
        for i in range(8):
            system = bal.linearize(q)
            if np.max(abs(system.residual)) < 1e-11:
                return q, Case(source.surf, source.law, bal.orbit(q, i))
            q = q - system.solve(system.residual)
        raise ArithmeticError("Unresolved midpoint solution")

    points = [solve(reduced, p) for p in seeds]
    checks = recover(frames, hz, [case for _, case in points], solver)
    previous = 0.0
    for rank, ((q, case), seed, (_, check)) in enumerate(
        zip(points, seeds, checks, strict=True), 1
    ):
        amplitude = abs(model.surf.area @ case.orbit.displacement[1, :, 0])
        if amplitude < previous + 0.1:
            raise ArithmeticError("Lost a distinct branch")
        previous = amplitude
        diff = deltas(q, solve(full, seed)[0], solve(single, seed)[0]) if compare else {}
        yield dict(
            Hz=hz,
            rank=rank,
            rhs_shared=count,
            normal_um=amplitude,
            predicted_um=seed.amplitude,
            **case.metrics(),
            **check,
            **diff,
        )


def tangent_error(full, point):
    """代回全列切线 / Relative tangent residual on the independently assembled port map."""
    system = full.balance(point.hz).linearize(point.q)
    column = full.slope(point.hz, system.reaction)
    v = point.tangent[:-1]
    error = system.jacobian @ v + column * point.tangent[-1]
    return np.max(abs(error)) / np.max(abs(v))


def extremum(frames, solver, model, seed, kind, compare):
    reduced, count, full, single = anchor(frames, solver, model, seed.hz, [seed], compare)
    point = branch.refine(reduced, seed, kind)
    row = branch.verify(frames, solver, reduced, point, kind)
    if compare:
        reference = branch.refine(full, seed, kind)
        net = branch.refine(single, seed, kind)
        row.update(deltas(point.q, reference.q, net.q))
        row.update(load_delta_Hz=net.hz - reference.hz, tangent_delta_Hz=point.hz - reference.hz)
        row.update(load_error=tangent_error(full, net), tangent_error=tangent_error(full, point))
        if not row["tangent_error"] < 1e-7:
            raise ArithmeticError("Directional tangent disagrees with full-port reference")
    return dict(rhs=count, predicted_Hz=seed.hz, **row)


def study(split, solver, *, compare=None):
    """Static even/odd maps plus 48 modes, H7. Only marked solutions are FE verified."""
    if compare not in (None, "roots", "all"):
        raise ValueError("Comparison must be 'roots', 'all' or None")
    hz, _ = branch.reference(split, solver)
    Joint._blocks.cache_clear()
    modes.cache_clear()
    frames, area, x = sectors(split)
    static = [s.direct(0, solver) for s in frames]
    shapes = [s.modes(solver) for s in frames]
    # G(0) + G₄₈(f) − G₄₈(0), respecting EO4 harmonic parity.
    base = interpolate(static * 4, shapes, 0.0, hz)
    model = Anchor(surface(x, area, 0), Law(0.22, 0.10, P, 0.30, samples=128), base, shapes, hz)
    initial = model.balance(hz).solve()
    path = branch.scan(model, initial.displacement)
    seeds = [path[0], *branch.events(model, path[1:], lambda p: p.hz - hz)]
    folds = branch.events(model, path, lambda p: p.tangent[-1])
    peaks = branch.events(model, path, lambda p: p.rate)
    if (len(seeds), len(folds), len(peaks)) != (3, 2, 1):
        raise ArithmeticError("Unresolved branch topology")
    results = list(roots(frames, solver, model, seeds, compare))
    print(split, hz, [float(row["normal_um"]) for row in results], flush=True)
    turns = []
    for kind, p in zip(("upper", "lower", "peak"), folds + peaks, strict=True):
        row = extremum(frames, solver, model, p, kind, compare == "all")
        print(split, kind, row["Hz"], row["normal_um"], row["sensitivity"], flush=True)
        turns.append(row)
    checked = results + turns if compare == "all" else results
    if compare and max(r["tangent_delta_um"] for r in checked) > 1e-6:
        raise ArithmeticError("Directional correction disagrees with full-port reference")
    return dict(roots=results, turns=turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, nargs="+", choices=range(1, 6), default=[1])
    parser.add_argument("--solver", choices=["scipy", "pardiso"], default="scipy")
    parser.add_argument(
        "--compare",
        choices=("roots", "all"),
        nargs="?",
        const="all",
        help="Also assemble every dynamic column at the midpoint or at all anchors",
    )
    args = parser.parse_args()
    rows = dict(roots=[], turns=[])
    for split in dict.fromkeys(args.split):
        for name, data in study(split, args.solver, compare=args.compare).items():
            rows[name].extend(dict(split=split, **r) for r in data)
            table(PAPER, "port_" + name, rows[name])
        geometry.cache_clear()


if __name__ == "__main__":
    main()
