"""EO4 逐节点叶冠 / Axial resonance locus with two-tangent distributed contact."""

import argparse
from dataclasses import dataclass, replace
from math import tau

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import PhaseGrid
from nhp.harmonic.jenkins import pairs
from papers.shroud import (
    Anchor,
    Case,
    correct,
    field_adjoint,
    interpolate,
    recover,
    sectors,
    surface,
)

PAPER = "2006_direct_resonance"


def gradient(case):
    """d|a| = Re(conj(a) da)/|a|, where a = Σ wⱼ (aⱼ−i bⱼ)/2."""
    a = case.axial
    if not abs(a) > 0:
        raise ArithmeticError("Undefined gradient of a zero axial amplitude")
    nh, p, _ = case.orbit.displacement.shape
    grad = np.zeros((p, 3, 2 * nh - 1))
    grad[:, 2, 1:3] = case.surface.area[:, None] * np.array([a.real, -a.imag]) / (2 * abs(a))
    return grad


@dataclass
class Point:
    hz: float
    case: Case
    slopes: dict
    residual: float
    local: dict | None = None

    @property
    def amplitude(self):
        return abs(self.case.axial)

    def row(self):
        return dict(
            preload_N=self.case.law.preload,
            hz=self.hz,
            **self.case.metrics(),
            residual_um=self.residual,
            **{f"dA_d{k}": v for k, v in self.slopes.items()},
        )


def evaluate(model, hz, seed=None, *, by_point=False):
    """Solve the branch and one adjoint for five independent derivatives."""
    eq = model.balance(hz)
    initial = None if seed is None else seed.case.orbit.displacement
    if model.law.method == "continuous":
        orbit, lin = eq.newton(initial, with_tangent=True)
    else:
        orbit = eq.newton(initial, fallback=1e-7)
        q = pairs(orbit.displacement.reshape(eq.free.shape))
        # 用差分校正的试步也必须重算解析切线 / Never certify a peak using a fallback.
        lin = eq.linearize(q)
    case = Case(model.surf, model.law, orbit, model.grid)
    defect = float(np.max(abs(lin.residual)))
    if defect > 2e-9:
        raise ArithmeticError(f"Inconsistent harmonic residual {defect:g}")
    adj = lin.solve(gradient(case), transpose=True)
    # One shared reaction dual for all contact parameters. The frequency also
    # changes the free response and receptance, so keep its separate column.
    local = lin.contributions(eq.reaction_dual(adj))
    slopes = {"hz": -np.vdot(adj, model.slope(hz, lin.reaction))}
    slopes.update({k: values.sum() for k, values in local.items()})
    return Point(hz, case, slopes, defect, local if by_point else None)


def peak(model, guess, *, seed=None, width=2.0, side=0.1):
    """Follow one smooth maximum. A sign jump alone is insufficient."""
    if not 0 < side < width or guess <= width:
        raise ValueError("Require 0 < side < width < guess")
    points = {}

    def at(f):
        if f not in points:
            prev = points[min(points, key=lambda x: abs(f - x))] if points else seed
            points[f] = evaluate(model, f, prev)
        return points[f]

    def slope(f):
        return at(f).slopes["hz"]

    for span in (width, 2 * width, 4 * width, 8 * width):
        if guess > span and slope(guess - span) > 0 > slope(guess + span):
            break
    else:
        raise ArithmeticError("Missing bracket for axial maximum")
    hz = brentq(slope, guess - span, guess + span, xtol=1e-7)
    left, top, right = at(hz - side), at(hz), at(hz + side)
    if not (
        abs(top.slopes["hz"]) < 2e-8
        and left.slopes["hz"] > 0 > right.slopes["hz"]
        and top.amplitude > max(left.amplitude, right.amplitude)
    ):
        raise ArithmeticError(f"Corner or unresolved maximum at {hz:g} Hz")
    return top


def minimum(model, guess, *, bounds=(2.20, 2.40), step=0.01):
    """最小化局部受迫峰 / Minimize the peak envelope, retaining the two side peaks.

    A bounded search is local and assumes one trough in the supplied interval.
    Report the preload slope, never turn a jump into a zero by bisection.
    """
    lo, hi = bounds
    if not (0 <= lo < hi and 0 < 2 * step < hi - lo):
        raise ValueError("Need a nonnegative interval with room for both neighbors")
    points = {}

    def at(p):
        if p not in points:
            prev = points[min(points, key=lambda x: abs(p - x))] if points else None
            current = replace(model, law=replace(model.law, preload=p))
            center = guess if prev is None else prev.hz
            points[p] = peak(current, center, seed=prev)
        return points[p]

    opt = minimize_scalar(
        lambda p: at(p).amplitude, method="bounded", bounds=bounds, options={"xatol": 1e-5}
    )
    if not opt.success or not lo < opt.x - step < opt.x + step < hi:
        raise ArithmeticError("Minimum too close to the boundary or unresolved")
    left, best, right = [at(opt.x + i * step) for i in (-1, 0, 1)]
    if not (
        best.amplitude < min(left.amplitude, right.amplitude)
        and left.slopes["preload"] < 0 < right.slopes["preload"]
    ):
        raise ArithmeticError("Peak envelope did not pass the two-sided check")
    return left, best, right


def verify(frames, model, point, solver="scipy", *, preload_direction=None):
    """一次净载荷校正，随后独立重放与转置求解 / Check both primal and dual fields."""
    if preload_direction is not None and (
        np.shape(preload_direction) != model.surf.area.shape
        or np.iscomplexobj(preload_direction)
        or not np.isfinite(preload_direction).all()
    ):
        raise ValueError("Expected one real preload perturbation per point")
    hz = point.hz
    maps = interpolate(model.base, model.modes, model.ref, hz)
    case, history = correct(frames, hz, maps, point.case, solver)
    [(case, row)] = recover(frames, hz, [case], solver)
    eq = replace(
        model,
        surf=case.surface,
        law=case.law,
        grid=case.grid,
        preload_offset=case.orbit.preload_offset,
    ).balance(hz)
    q = pairs(case.orbit.displacement.reshape(eq.free.shape))
    slopes, dual = field_adjoint(
        frames,
        hz,
        case,
        eq.linearize(q),
        gradient(case),
        solver,
        by_point=preload_direction is not None,
    )
    if preload_direction is not None:
        direction = slopes["preload"] @ preload_direction
        slopes = {k: np.sum(v) if k != "hz" else v for k, v in slopes.items()}
        slopes["tilt"] = direction
    if abs(slopes["hz"]) > 2e-8:
        raise ArithmeticError(f"Unresolved full FE slope {slopes['hz']:g} µm/Hz. Re-anchor here.")
    return dict(
        **row,
        initial_jump_um=history[0],
        dual_residual=dual[-1],
        full_axial_um=abs(case.axial),
        **{f"full_dA_d{k}": v for k, v in slopes.items()},
    )


def locus(model, guess, pressures):
    """One-sided continuation from a known pressure using the last two peak frequencies."""
    previous = None
    rate = 0.0
    for p in pressures:
        current = replace(model, law=replace(model.law, preload=float(p)))
        if previous is not None:
            delta = p - previous.case.law.preload
            if not delta:
                raise ValueError("Need distinct successive pressures")
            guess = previous.hz + rate * delta
        point = peak(current, guess, seed=previous)
        if previous is not None:
            rate = (point.hz - previous.hz) / delta
        previous = point
        yield point


def sweep(model, top, step=1.0, count=16):
    """以校正峰为中心向两边扫频 / Warm-start both sides separately."""
    current = replace(
        model,
        surf=top.case.surface,
        law=top.case.law,
        grid=top.case.grid,
        preload_offset=top.case.orbit.preload_offset,
    )
    rows = {top.hz: top.amplitude}
    for sign in (-1, 1):
        seed = top.case.orbit.displacement
        for i in range(1, count + 1):
            f = top.hz + sign * i * step
            orbit = current.balance(f).newton(seed, fallback=1e-7)
            rows[f] = abs(Case(current.surf, current.law, orbit, current.grid).axial)
            seed = orbit.displacement
    return sorted(rows.items())


def plot_locus(model, track, name):
    from papers.output import COLORS, plot, save, table

    fig, (frf, envelope) = plot()
    rows = []
    for i, color in zip(np.linspace(0, len(track) - 1, 7, dtype=int), COLORS):
        point = track[i]
        p = point.case.law.preload
        values = sweep(model, point)
        frf.plot(*zip(*values), label=f"{p:g} N", color=color)
        rows.extend(dict(preload_N=p, hz=f, axial_um=a) for f, a in values)
    table(PAPER, name + "_sweeps", rows)
    h = [v.hz for v in track]
    a = [v.amplitude for v in track]
    p = [v.case.law.preload for v in track]
    frf.plot(h, a, ".--", color="#212e36", label="Peak locus", lw=1)
    frf.set(
        title="EO4   /   Local frequency responses",
        xlabel="Excitation (Hz)",
        ylabel="Axial amplitude (µm)",
    )
    frf.legend(fontsize=8, ncol=2)
    envelope.plot(p, a, ".-")
    envelope.set(title="Peak envelope", xlabel="Joint preload (N)", ylabel="Peak amplitude (µm)")
    save(PAPER, name, fig)


def prepare(s, h, n, solver="scipy", offset=0.0):
    """Shared FE anchor and two local frequency guesses in Hz."""
    if h < 1 or n < max(4, 2 * h + 1) or not np.isfinite(offset):
        raise ValueError("Need H ≥ 1, N ≥ max(4, 2H+1) and a finite sampling offset")
    ref, guess, trough = {
        1: (2800, 2805.5, 2780),
        2: (2699, 2707.7, 2682),
        3: (2676, 2685.5, 2660),
        5: (2662, 2672, 2646),
    }[s]
    frames, area, x = sectors(s)
    modes = [a.modes(solver) for a in frames]
    base = [frames[j % 2].direct(tau * ref * j, solver) for j in range(h + 1)]
    model = Anchor(
        surface(x, area, 0),
        Law(0.22, 0.10, 3, 0.3, n),
        base,
        modes,
        ref,
        PhaseGrid(2, tau * offset / n),
    )
    return frames, model, guess, trough


def main():
    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(1, 2, 3, 5), default=1)
    parser.add_argument("--harmonics", type=int, default=3)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--offset", type=float, default=0.0, help="offset in time steps")
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--locus", action="store_true", help="trace and plot the local peak family")
    parser.add_argument("--minimum", action="store_true", help="search the 2.2–2.4 N trough")
    args = parser.parse_args()
    s, h, n = args.split, args.harmonics, args.samples
    frames, model, guess, trough = prepare(s, h, n, args.solver, args.offset)
    name = f"axial_s{s}_h{h}_n{n}_shift{args.offset:g}"
    point = peak(model, guess)
    check = verify(frames, model, point, args.solver)
    table(PAPER, name + "_check", [dict(**point.row(), **check)])
    print(
        f"3 N: {point.hz:.7f} Hz, {point.amplitude:.7f} µm, full slope {check['full_dA_dhz']:.3g} µm/Hz"
    )
    if args.minimum:
        path = minimum(model, trough)
        table(PAPER, name + "_minimum", [p.row() for p in path])
        center = path[1]
        check = verify(frames, model, center, args.solver)
        table(PAPER, name + "_minimum_check", [dict(**center.row(), **check)])
        print(f"Local minimum: {center.case.law.preload:.6f} N, {center.amplitude:.6f} µm")
    if args.locus:
        track = list(locus(model, guess, np.arange(30, 11, -1) / 10))[::-1]
        track += list(locus(model, guess, np.arange(30, 51) / 10))[1:]
        table(PAPER, name + "_locus", [p.row() for p in track])
        plot_locus(model, track, name)


if __name__ == "__main__":
    main()
