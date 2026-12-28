"""EO4 双切向叶冠 / Separate harmonic truncation from unresolved tangential slip."""

import argparse
from dataclasses import replace
from math import tau

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic.jenkins import pairs
from papers.output import table
from papers.shroud import Anchor, Case, recover, sectors, surface

from . import distributed_folds as phase
from .mesh_folds import PAPER, P


def resolutions(continuous, high_order=False):
    """一次只改变一个离散参数 / Same H for the time study, same N for the H study."""
    law = Law(0.22, 0.10, P, 0.30)
    yield 1, replace(law, samples=4)
    for n in (16, 32, 64, 128, 256, 512):
        yield 7, replace(law, samples=n)
    for h in (1, 3, 5, 9, 11, 13):
        yield h, replace(law, samples=512)
    if high_order:
        for h in (15, 21, 31, 41):
            yield h, replace(law, samples=512)
    if continuous:
        # Both ODE paths use max(samples, 16 H). First vary tolerance, then step bound.
        for n, tol in ((16, 1e-8), (32, 1e-10), (224, 1e-10)):
            yield 7, replace(law, method="continuous", samples=n, rtol=tol)


def diagnose(model, hz, orbit):
    """相同位移重放 / Re-evaluate the given state on 1024 intervals without rebalancing."""
    law, z = model.law, orbit.displacement
    q = pairs(z.reshape(len(z), -1))
    residual = np.max(abs(model.balance(hz).residual(q)))
    if not residual < 1e-9:
        raise ArithmeticError("EO4 discrete balance did not close")
    fine = replace(model, law=replace(law, method="return", samples=1024))
    replay = np.max(abs(fine.balance(hz).residual(q)))
    metrics = Case(model.surf, law, orbit).metrics()
    flags = []
    if min(orbit.work) <= -1e-9:
        flags.append("negative_work")
    if metrics["violation_N"] > 1e-9:
        flags.append("false_stick")
    return dict(
        H=len(z) - 1,
        method=law.method,
        samples=law.samples,
        rtol=law.rtol if law.method == "continuous" else None,
        Hz=hz,
        normal_um=abs(model.surf.area @ z[1, :, 0]),
        min_work_uJ=min(orbit.work),
        residual_um=residual,
        replay_um=replay,
        flags="+".join(flags) or "none",
        **metrics,
    )


def check(frames, solver, model, name, orbit, point=None):
    """保留反例 / Keep negative losses as failed trials, never as verified FE states."""
    hz = model.ref if point is None else point.hz
    row = diagnose(model, hz, orbit)
    fields = ("jump_um", "field_bound_N", "balance_uJ", "Jv_ratio", "sensitivity", "central")
    data = {}
    if "negative_work" not in row["flags"]:
        if point is None:
            case = Case(model.surf, model.law, orbit)
            [(_, data)] = recover(frames, hz, [case], solver)
        else:
            data = phase.verify(frames, solver, model, point, name)
    return dict(point=name, **row, **{k: data.get(k) for k in fields})


def roots(model, seeds):
    """Independently lift all three one-tangent solutions, then rebalance at the chosen H."""
    bal = model.balance(model.ref)
    for seed in seeds:
        z = np.zeros((len(model.base), len(bal.area), 3), complex)
        q = seed[: len(z)]
        z[: len(q), :, 0], z[: len(q), :, 2] = q[:, 1, None], q[:, 0, None]
        if model.law.method == "continuous":
            warm = replace(model.law, method="return", samples=128)
            initial = replace(model, law=warm).balance(model.ref).solve(initial=z)
            orbit, _ = bal.newton(initial.displacement, tol=5e-12, with_tangent=True)
            yield orbit
        else:
            yield bal.solve(initial=z)


def study(solver="scipy", *, continuous=False, high_order=False, settings=None):
    settings = list(resolutions(continuous, high_order) if settings is None else settings)
    highest = max(7, *(h for h, _ in settings))
    hz, seeds = phase.reference(1, solver)
    frames, area, x = sectors(1)
    dc = frames[0].direct(0, solver)
    modes = [frame.modes(solver) for frame in frames]

    def direct(f):
        return [dc, *[frames[h % 2].direct(tau * h * f, solver) for h in range(1, highest + 1)]]

    base = direct(hz)
    law = Law(0.22, 0.10, P, 0.30, samples=128)
    anchor = Anchor(surface(x, area, 0), law, base[:8], modes, hz)
    start = anchor.balance(hz).solve()
    path = phase.scan(anchor, start.displacement)
    upper, lower = phase.events(anchor, path, lambda p: p.tangent[-1])
    # 同一折点附近共用全阶柔度。Pad the H7 predictor, never the H7 solution.
    events = []
    for name, seed in (("upper", upper), ("lower", lower)):
        q = np.pad(seed.q, ((0, 0), (0, 0), (0, 2 * (highest - 7))))
        events.append((name, replace(seed, q=q), direct(seed.hz)))

    rows = []
    for h, law in settings:
        model = replace(anchor, law=law, base=base[: h + 1])
        current = [
            check(frames, solver, model, f"root_{i}", orbit)
            for i, orbit in enumerate(roots(model, seeds), 1)
        ]
        if min(np.diff([row["normal_um"] for row in current])) < 0.1:
            raise ArithmeticError("Lost a distinct EO4 solution")
        for name, seed, original in events:
            local = replace(model, ref=seed.hz, base=original[: h + 1])
            point = phase.refine(local, seed, name)
            orbit = local.balance(point.hz).orbit(point.q, point.steps)
            current.append(check(frames, solver, local, name, orbit, point))
        print(h, law.method, law.samples, [r["flags"] for r in current], flush=True)
        rows.extend(current)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--continuous", action="store_true", help="also run the slow ODE checks")
    parser.add_argument("--high-order", action="store_true", help="extend the H sweep to 41")
    args = parser.parse_args()
    rows = study(args.solver, continuous=args.continuous, high_order=args.high_order)
    table(PAPER, "branch_resolution", rows)


if __name__ == "__main__":
    main()
