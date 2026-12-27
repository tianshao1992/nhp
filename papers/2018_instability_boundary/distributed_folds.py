"""双切向 EO4 的多解、折点与幅值峰 / Phase continuation without Floquet labels."""

import argparse
from dataclasses import dataclass, replace
from math import tau

import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, gmres

from nhp.forces.jenkins import Law
from nhp.forces.jenkins_tangent import TangentError
from nhp.harmonic.jenkins import pairs, phasors
from papers.disk import Joint, geometry, modes, problem
from papers.full_order import phasor
from papers.output import plot, save, table
from papers.response import crossings, trace
from papers.shroud import Anchor, Case, field_slope, recover, sectors, surface

from .mesh_folds import PAPER, P, fold


def section(area, q, angle):
    """e=(cos φ,sin φ), n=(-sin φ,cos φ). Constrain n·q₁=0 and require e·q₁>0."""
    mean = area @ q[:, 0, 1:3]
    c, s = np.cos(angle), np.sin(angle)
    row = np.zeros_like(q)
    row[:, 0, 1:3] = np.outer(area, [-s, c])
    return [c, s] @ mean, [-s, c] @ mean, row.ravel()


def bordered(jac, column, row, rhs):
    """Solve [R_q R_f; C_q 0]. 折点处 R_q 奇异，不能先单独求逆。"""

    def product(x):
        return np.r_[jac @ x[:-1] + column * x[-1], row @ x[:-1]]

    op = LinearOperator((row.size + 1,) * 2, matvec=product, dtype=float)
    x, info = gmres(op, rhs, rtol=1e-9, atol=1e-14, restart=50, maxiter=5)
    if (
        info
        or not np.isfinite(x).all()
        or np.linalg.norm(op @ x - rhs) > 2e-9 * np.linalg.norm(rhs) + 2e-14
    ):
        raise ArithmeticError("Unresolved phase section")
    return x


@dataclass
class Point:
    hz: float
    q: np.ndarray
    phase: float
    tangent: np.ndarray  # [dq/dφ, df/dφ]
    amplitude: float
    rate: float  # dA/dφ
    steps: int
    retries: int = 0

    def advance(self, model, target):
        delta = (target - self.phase) * self.tangent
        return correct(
            model, self.hz + delta[-1], self.q + delta[:-1].reshape(self.q.shape), target
        )


def correct(model, hz, q, target):
    """固定平均法向相位 / Newton correction and tangent on the same phase section."""
    area = model.surf.area
    for step in range(11):
        system = model.balance(hz).linearize(q)
        column = model.slope(hz, system.reaction)
        amplitude, error, row = section(area, q, target)
        rhs = -np.r_[system.residual.ravel(), error]
        if np.max(abs(rhs)) < 1e-10:
            if not amplitude > 1e-10:
                raise ArithmeticError("Zero amplitude or opposite phase")
            tangent = bordered(system.jacobian, column, row, np.r_[np.zeros(q.size), amplitude])
            rate = section(area, tangent[:-1].reshape(q.shape), target)[0]
            return Point(hz, q, target, tangent, amplitude, rate, step)
        delta = bordered(system.jacobian, column, row, rhs)
        q = q + delta[:-1].reshape(q.shape)
        hz += delta[-1]
    raise ArithmeticError("Phase correction failed")


def proceed(model, point, step):
    """仅在扫相位时退步 / A switching trial may have no unique tangent."""
    for retry in range(7):
        try:
            trial = point.advance(model, point.phase + step / 2**retry)
            return replace(trial, retries=retry)
        except TangentError:
            if retry == 6:
                raise


def scan(model, initial):
    """From one Anderson solution through two folds and a normal-amplitude peak."""
    q = pairs(initial.reshape(len(initial), -1))
    angle = -np.angle(model.surf.area @ initial[1, :, 0])
    if not 0 < angle < np.deg2rad(3):
        raise ValueError("Expected the small-lag EO4 branch")
    first = correct(model, model.ref, q, angle)
    path = [first]
    while path[-1].phase < np.deg2rad(148):
        step = min(np.deg2rad(4), path[-1].phase * 0.08)
        path.append(proceed(model, path[-1], step))
    return path


def locate(model, left, right, key):
    """求同频交点、折点或峰值 / Root-finding always corrects HB at the trial phase."""

    points = {left.phase: left, right.phase: right}

    def scalar(angle):
        if angle not in points:
            points[angle] = left.advance(model, angle)
        return key(points[angle])

    angle = brentq(scalar, left.phase, right.phase, xtol=1e-12)
    return points[angle]


def events(model, path, key):
    found = []
    for a, b in zip(path, path[1:]):
        if key(a) == 0:
            found.append(a)
        elif key(a) * key(b) < 0:
            found.append(locate(model, a, b, key))
    if path and key(path[-1]) == 0:
        found.append(path[-1])
    return found


def target(point, kind):
    return point.rate if kind == "peak" else point.tangent[-1]


def refine(model, seed, kind):
    """局部重锚或扰动预压后重新求根。Repeat the phase search near a known event."""
    q = seed.q[..., : 2 * len(model.base) - 1]
    point = correct(model, seed.hz, q, seed.phase)
    a, b = [point.advance(model, seed.phase * factor) for factor in (0.998, 1.002)]
    return locate(model, a, b, lambda p: target(p, kind))


def verify(frames, solver, model, point, kind):
    """Check both sides, FE recovery and the sensitivity of the moving extremum."""
    peak = kind == "peak"
    sign = 1 if kind == "lower" else -1
    minus, plus = [point.advance(model, point.phase * s) for s in (0.998, 1.002)]

    def value(p):
        return p.amplitude if peak else p.hz

    if not (
        sign * target(minus, kind) < 0 < sign * target(plus, kind)
        and min(sign * (value(p) - value(point)) for p in (minus, plus)) > 1e-7
    ):
        raise ArithmeticError("Wrong turning direction")

    bal = model.balance(point.hz)
    case = Case(model.surf, model.law, bal.orbit(point.q, point.steps), model.grid)
    [(_, check)] = recover(frames, point.hz, [case], solver)
    system = bal.linearize(point.q)
    column = field_slope(frames, point.hz, case, solver).ravel()
    _, _, row = section(bal.area, point.q, point.phase)

    def derivative(rhs):
        delta = bordered(system.jacobian, column, row, rhs)
        rate = section(bal.area, delta[:-1].reshape(point.q.shape), point.phase)[0]
        return delta, rate if peak else delta[-1]

    tangent, stationarity = derivative(np.r_[np.zeros(point.q.size), point.amplitude])
    v = tangent[:-1]
    null = np.max(abs(system.jacobian @ v)) / np.max(abs(v))
    _, slope = derivative(-np.r_[system.partials["preload"].ravel(), 0.0])
    dp = 1e-5
    shifted = []
    for delta in (-dp, dp):
        law = replace(model.law, preload=model.law.preload + delta)
        shifted.append(value(refine(replace(model, law=law), point, kind)))
    numerical = (shifted[1] - shifted[0]) / (2 * dp)
    if not (
        abs(stationarity) < 1e-5
        and (abs(tangent[-1]) > 1e-3 if peak else null < 1e-8)
        and np.isclose(slope, numerical, rtol=2e-5, atol=2e-6)
    ):
        raise ArithmeticError(
            f"Extremum check failed: {stationarity=}, {null=}, {slope=}, {numerical=}"
        )
    quadrature = point.advance(model, np.pi / 2) if peak else None
    return dict(
        kind=kind,
        Hz=point.hz,
        normal_um=point.amplitude,
        lag_deg=np.rad2deg(point.phase),
        Hz_rad=tangent[-1],
        dtarget_rad=stationarity,
        left_value=value(minus),
        right_value=value(plus),
        Jv_ratio=null,
        quadrature_Hz=quadrature.hz if peak else None,
        quadrature_um=quadrature.amplitude if peak else None,
        unit="um/N" if peak else "Hz/N",
        sensitivity=slope,
        central=numerical,
        **case.metrics(),
        **check,
    )


def reference(split, solver):
    """同一检验频率 / Reuse the one-tangent midpoint and three independent starting guesses."""
    hb = problem(P, h=7, count=48, split=split, solver=solver)
    fn = np.sqrt(hb.model.lam[1, 1]) / tau
    path = trace(hb, fn - 45, fn + 475, step=1.3)
    turns = np.flatnonzero(np.diff(np.sign(np.diff([f for f, _ in path])))) + 1
    if len(turns) != 2:
        raise ArithmeticError("Expected two one-tangent reference turns")
    hz = np.mean([fold(hb, P, *path[i])[1]["Hz"] for i in turns])
    seeds = [phasor(q) for q in crossings(hb, path, hz)]
    if len(seeds) != 3:
        raise ArithmeticError("Expected three reference seeds")
    return hz, seeds


def check_roots(frames, solver, model, seeds, roots, harmonics, first):
    """Independent fixed-frequency Anderson solves, then direct net-load FE recovery."""
    cases = []
    small = {}
    for h in harmonics:
        bal = replace(model, base=model.base[: h + 1]).balance(model.ref)
        baseline = first if h == len(model.base) - 1 else bal.solve()
        small[h] = abs(bal.area @ baseline.displacement[1, :, 0])
        for seed in seeds:
            # 旧模型 [轴向,法向] → 每点 [法向,径向,轴向]。Do not scale jumps by area.
            z = np.zeros((h + 1, len(bal.area), 3), complex)
            z[:, :, 0] = seed[: h + 1, 1, None]
            z[:, :, 2] = seed[: h + 1, 0, None]
            cases.append(Case(model.surf, model.law, bal.solve(initial=z), model.grid))
    for i, (case, check) in enumerate(recover(frames, model.ref, cases, solver)):
        orbit = case.orbit
        h = len(orbit.displacement) - 1
        rank = i % 3
        q = pairs(orbit.displacement.reshape(h + 1, -1))
        seed = roots[rank].q[..., : 2 * h + 1]
        truncated = np.max(abs(q - seed))
        # A truncated H7 root is not an H3 solution. Rebalance at the lower
        # order before comparing with the independently lifted Anderson root.
        if h < len(model.base) - 1:
            bal = replace(model, base=model.base[: h + 1]).balance(model.ref)
            lower = bal.newton(phasors(seed))
            seed = pairs(lower.displacement.reshape(h + 1, -1))
        error = np.max(abs(q - seed))
        if error > 1e-6:
            raise ArithmeticError("Lifted root and phase continuation disagree")
        if rank == 0 and abs(small[h] - abs(model.surf.area @ orbit.displacement[1, :, 0])) > 1e-6:
            raise ArithmeticError("Full-stick seed selected another branch")
        yield dict(
            H=h,
            Hz=model.ref,
            rank=rank + 1,
            normal_um=abs(model.surf.area @ orbit.displacement[1, :, 0]),
            stick_start_um=small[h],
            phase_delta_um=error,
            truncated_delta_um=truncated,
            **case.metrics(),
            **check,
        )


def study(split, solver, harmonics, samples):
    highest = max(harmonics)
    if samples < 2 * highest + 1:
        raise ValueError("Need at least 2H+1 phase intervals")
    hz, seeds = reference(split, solver)
    Joint._blocks.cache_clear()
    modes.cache_clear()
    frames, area, x = sectors(split)
    surf = surface(x, area, 0)
    law = Law(0.22, 0.10, P, 0.30, samples=samples)

    dc = frames[0].direct(0, solver)

    def direct(f):
        return [dc, *[frames[h % 2].direct(tau * h * f, solver) for h in range(1, highest + 1)]]

    model = Anchor(surf, law, direct(hz), [s.modes(solver) for s in frames], hz)
    first = model.balance(hz).solve()
    path = scan(model, first.displacement)
    roots = [path[0], *events(model, path[1:], lambda p: p.hz - hz)]
    turns = events(model, path, lambda p: p.tangent[-1])
    peaks = events(model, path, lambda p: p.rate)
    if (len(roots), len(turns), len(peaks)) != (3, 2, 1) or min(
        np.diff([p.amplitude for p in roots])
    ) < 0.1:
        raise ArithmeticError("Unresolved EO4 branch topology")
    print(split, hz, [round(float(p.amplitude), 7) for p in roots], flush=True)
    rows = dict(
        path=[
            dict(
                H=highest,
                Hz=p.hz,
                normal_um=p.amplitude,
                lag_deg=np.rad2deg(p.phase),
                Hz_rad=p.tangent[-1],
                um_rad=p.rate,
                steps=p.steps,
                retries=p.retries,
            )
            for p in path
        ],
        roots=list(check_roots(frames, solver, model, seeds, roots, harmonics, first)),
        turns=[],
    )
    for kind, seed in zip(("upper", "lower", "peak"), turns + peaks, strict=True):
        # 每个极值重新做全阶柔度，低阶共享截断前缀。Share one anchor across H.
        base = direct(seed.hz)
        for h in harmonics:
            local = replace(model, base=base[: h + 1], ref=seed.hz)
            predicted = local.balance(seed.hz).residual(seed.q[..., : 2 * h + 1])
            point = refine(local, seed, kind)
            row = verify(frames, solver, local, point, kind)
            print(split, h, kind, row["Hz"], row["normal_um"], row["sensitivity"], flush=True)
            rows["turns"].append(
                dict(H=h, predictor_Hz=seed.hz, predictor_residual_um=np.max(abs(predicted)), **row)
            )
    return rows


def draw(split, rows, axes):
    """The continuous line uses local modal increments. Symbols identify FE checks."""
    path = rows["path"]
    highest = path[0]["H"]
    ref = rows["roots"][0]["Hz"]
    for ax, key in zip(axes, ("normal_um", "lag_deg")):
        (line,) = ax.plot(
            [p["Hz"] - ref for p in path],
            [p[key] for p in path],
            label=f"s={split}  /  {ref:.2f} Hz",
        )
        for p in rows["turns"]:
            if p["H"] == highest:
                ax.scatter(
                    p["Hz"] - ref,
                    p[key],
                    marker="*" if p["kind"] == "peak" else "D",
                    color=line.get_color(),
                    s=72,
                    edgecolor="white",
                    zorder=3,
                )
    for p in rows["roots"]:
        if p["H"] == highest:
            axes[0].scatter(
                0, p["normal_um"], color=line.get_color(), s=42, edgecolor="white", zorder=3
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, nargs="+", choices=range(1, 6), default=[1])
    parser.add_argument("--solver", choices=["scipy", "pardiso"], default="scipy")
    parser.add_argument("--harmonics", type=int, nargs="+", choices=(3, 5, 7), default=[3, 5, 7])
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()
    fig, axes = plot()
    all_rows = {name: [] for name in ("path", "roots", "turns")}
    for split in dict.fromkeys(args.split):
        rows = study(split, args.solver, sorted(set(args.harmonics)), args.samples)
        draw(split, rows, axes)
        for name, data in rows.items():
            all_rows[name].extend(dict(split=split, samples=args.samples, **row) for row in data)
            table(PAPER, f"phase_{name}", all_rows[name])
        geometry.cache_clear()
    axes[0].set(
        title="EO4   /   circles: coexisting roots", ylabel="Mean normal jump (µm)", yscale="log"
    )
    axes[1].set(title="Diamonds: folds   /   star: amplitude peak", ylabel="Normal phase lag (°)")
    marks = [1.5, 2, 3, 5, 10, 20, 30]
    axes[0].set_yticks(marks, labels=marks)
    axes[0].minorticks_off()
    axes[0].legend(loc="lower left", fontsize=8)
    for ax in axes:
        ax.axvline(0, color="grey", ls="--", lw=0.8)
        ax.set_xlabel("Frequency relative to mesh reference (Hz)")
    save(PAPER, "phase_branch", fig)


if __name__ == "__main__":
    main()
