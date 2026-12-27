"""定频端口折返 / Follow a stiffness fold and recheck both crossings at fixed kₙ."""

import argparse
from dataclasses import dataclass, replace

import numpy as np
import torch

from nhp import HBConfig
from nhp.analysis import contact_cycle
from nhp.continuation import ArcLengthSolver, refine_turn, turn_gradient, turn_sections
from nhp.continuation.arclength import _tangent
from nhp.fem import ContactHarmonics
from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from nhp.harmonic.receptance import _pairs, _PortEquation
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_order import _work
from research.sparse_solvers.run import record

OMEGA = 1.4
SCALE = 0.005


@dataclass(frozen=True)
class Case:
    order: int
    preload: float
    target: float
    step: float
    ramp: tuple[float, ...]
    omega: float = OMEGA
    kt: float = 2.0
    mu: float = 0.3
    # Only correct bracketed intersections. 弧长追踪和折返定位的配置保持独立。
    crossing_krylov: int | None = None
    crossing_tol: float = 1e-10

    def law(self, k):
        return Friction((0, 1), self.kt, k, self.preload, self.mu, integration="event")


# 短加载路径只定位起点。The branch beyond the turn is unknown to the predictor.
CASES = {
    7: Case(7, 0.0, 1315.0, 2.5e-5, (10, 17.78, 31.62, 100, 1000, 1155, 1241, 1286, 1308)),
    31: Case(
        31, 0.15, 570.0, 1.25e-5, (10, 31.62, 42.17, 56.23, 100, 177.83, 316.23, 562.34, 568.7)
    ),
}


def forcing(order, *, drive=1):
    """Keep physical forcing at harmonic 2 when the response period doubles."""
    if drive not in (1, 2) or order < drive:
        raise ValueError("Include the driving harmonic in the retained basis")
    cfg = HBConfig(order, max(128, 4 * order), "analytic")
    b = np.zeros((order + 1, 2), complex)
    b[drive] = [1.0, -1j]
    return b, cfg


class _Path:
    """Adapt the real port equation to the existing pseudo-arclength corrector."""

    timing_hook = None
    device = "cpu"

    def __init__(self, solver, case, *, drive=1):
        self.case = case
        self.projection = None
        b, cfg = forcing(case.order, drive=drive)
        _, _, _, G, g = solver._project(case.omega, b, cfg, None)
        self.eq = _PortEquation(G, g, case.law(case.target), cfg, True, None)
        self.size = self.eq.free.size

    @staticmethod
    def scalar(value):
        return torch.as_tensor(value, dtype=torch.float64)

    def point(self, state, tangent, norm, turn=""):
        k = np.exp(state[0, -1].item() / SCALE)
        d = self.eq.phasor(state[0, :-1].numpy())
        d[0] = d[0].real
        direction = self.eq.phasor(tangent[0, :-1].numpy()) if turn else None
        return Point(k, d, tangent[0, -1].item(), norm, turn, direction)

    def parameter_columns(self, *names):
        """Project selected force derivatives from the current linearization."""
        indices = [self.size + self.projection.parameters.index(name) for name in names]
        columns = self.projection.jacobian[:, indices].reshape(-1, 4, len(names))
        return (self.eq.blocks @ columns).reshape(self.size, len(names))

    def equations(self, state, jacobian):
        y = state.numpy().ravel()
        k = np.exp(y[-1] / SCALE)
        q = y[:-1].reshape(-1, 2, 2)
        law = self.case.law(k)
        # Newton first requests R and then J at the same accepted state.
        # 位移和刚度必须同时完全相同，才能复用上一次的事件及切线。
        if self.projection is None or not self.projection.matches(law, q):
            self.projection = prepare(law, q, None)
        proj = self.projection
        f = proj.force.reshape(-1, 4, 1)
        r = y[:-1] + (self.eq.blocks @ f).ravel() - self.eq.free
        j = None
        if jacobian:
            # 输入列 [d, kₜ, kₙ, P, μ]。Chain rule for the final coordinate α log kₙ.
            df = proj.jacobian.reshape(len(q), 4, -1)
            jd = (self.eq.blocks @ df[:, :, : q.size]).reshape(q.size, q.size) + np.eye(q.size)
            dk = self.parameter_columns("ky").ravel() * (k / SCALE)
            j = torch.from_numpy(np.column_stack((jd, dk)))[None]
        return torch.from_numpy(r)[None], j


def correct(
    solver, law, order, seed, *, omega=OMEGA, verify_only=False, krylov_order=None, max_err=1e-10
):
    b, cfg = forcing(order)
    if verify_only:
        return solver.recover(omega, b, law, cfg, seed)
    return solver.solve(
        omega,
        b,
        law,
        cfg,
        initial=seed,
        reuse_state=True,
        polish=True,
        port_atol=2e-10,
        krylov_order=krylov_order,
        max_err=max_err,
    )


@dataclass(frozen=True)
class Point:
    """An accepted arc point or an extra stationary point. 切向分量对应缩放后的刚度。"""

    k: float
    d: np.ndarray
    slope: float
    residual: float
    turn: str = ""
    direction: np.ndarray | None = None
    fallback: str = ""


def maximum_sensitivity(solver, case, peak):
    """Local log derivatives of kₙ at a regular maximum on one event branch.

    将解析切线的参数列投影回端口。刚度坐标为 SCALE log(kₙ)，故最后除以 SCALE。
    """
    if (
        peak.turn != "max"
        or peak.direction is None
        or len(peak.d) != case.order + 1
        or not 0 < peak.k < np.inf
        or not all(0 < x < np.inf for x in (case.kt, case.preload, case.mu))
    ):
        raise ValueError("Need a directed maximum and positive finite contact parameters")
    path = _Path(solver, case)
    y = torch.from_numpy(np.r_[_pairs(peak.d), SCALE * np.log(peak.k)])[None]
    r, j = path.equations(y, True)
    if not r.abs().max() <= 1e-10:
        raise ArithmeticError("The supplied maximum is not in equilibrium")
    tangent = torch.from_numpy(np.r_[_pairs(peak.direction), peak.slope])
    partials = path.parameter_columns("kx", "n0", "mu") * [case.kt, case.preload, case.mu]
    slope = turn_gradient(j[0], tangent, torch.from_numpy(partials))
    return dict(zip(("kt", "preload", "mu"), (slope / SCALE).tolist(), strict=True))


def transfer_maximum(solver, case, peak, *, width=1.25e-5):
    """Rebalance a turn after enrichment or a small parameter change, with free stiffness.

    将旧峰与其位移切线补零。在三个横截面上同时解位移和刚度。
    width is a half-length in scaled coordinates. Requires a short regular chart.
    """
    n = case.order + 1 - len(peak.d)
    if peak.turn != "max" or peak.direction is None or n < 0 or not 0 < width < np.inf:
        raise ValueError("Need a directed maximum, same or higher order and positive half-width")
    pad = ((0, n), (0, 0))
    center = torch.from_numpy(np.r_[_pairs(np.pad(peak.d, pad)), SCALE * np.log(peak.k)])[None]
    t = torch.from_numpy(np.r_[_pairs(np.pad(peak.direction, pad)), 0.0])[None]
    offset = width * t / torch.linalg.vector_norm(t)
    path = _Path(solver, case)
    sections = turn_sections(path.equations, center - offset, center + offset)
    bracket = []
    for label, (z, tangent) in zip(("", "max", ""), sections, strict=True):
        r, _ = path.equations(z, False)
        bracket.append(path.point(z, tangent, r.abs().max().item(), label))
    a, b, c = bracket
    if not (a.slope > 0 > c.slope and b.k > max(a.k, c.k)):
        raise ArithmeticError("Transferred sections do not bracket a local maximum")
    return bracket


def _walk(solver, case, k, d, limit, step, refine, *, previous=None):
    path = _Path(solver, case)
    arc = ArcLengthSolver(path, case.step if step is None else step, max_err=1e-11)
    y = torch.from_numpy(np.r_[_pairs(d), SCALE * np.log(k)])[None]
    reference = torch.zeros_like(y)
    reference[0, -1] = 1
    if previous is not None:
        # 峰顶附近刚度分量接近零。Orient the first tangent by the outgoing chord.
        chord = np.r_[_pairs(d - previous.d), SCALE * np.log(k / previous.k)]
        length = np.linalg.norm(chord)
        if not 0 < length < np.inf:
            raise ValueError("Need a finite nonzero incoming chord")
        reference = torch.from_numpy(chord / length)[None]

    if refine:
        r, j = path.equations(y, True)
        slope = _tangent(j, reference)[0, -1].item()
        if not r.abs().max() <= 1e-10:
            raise ArithmeticError("Initial state is not in equilibrium")
        yield Point(k, d, slope, r.abs().max().item()), None
    for _ in range(limit):
        prev = y
        y = arc._advance(
            y, path.equations, torch.ones_like(y), 1.0, lambda _: True, ("kn",), reference=reference
        )
        reference = None  # Subsequent steps use the accepted tangent and adaptive step size.
        end = path.point(y, arc.last_tangent, arc.last_info.scaled_residual)
        if refine:
            if end.slope == 0 or slope == 0:
                raise ArithmeticError("Stationary endpoint needs a shifted arc step")
            if slope * end.slope < 0:
                # 不在回程重启求解器。Insert a turn without changing the arc direction.
                z, t = refine_turn(path.equations, prev, y)
                r, _ = path.equations(z, False)
                yield path.point(z, t, r.abs().max().item(), "max" if slope > 0 else "min"), None
            elif slope * (y - prev)[0, -1].item() < 0:
                raise ArithmeticError("Unresolved reversals inside one step, reduce step size")
            slope = end.slope
        yield end, arc.last_info


def extend_flanks(solver, case, arc, target, *, limit=16, step=5e-5):
    """Extend a three-point maximum until both flanks strictly bracket the target.

    从峰顶向两侧分别走，刚度必须单调下降。左侧逆序拼接时同时反转切线。
    """
    left, peak, right = arc
    if not (
        peak.turn == "max"
        and left.slope > 0 > right.slope
        and peak.k > max(left.k, right.k)
        and 0 < target < np.inf
    ):
        raise ValueError("Need a directed maximum and positive finite target")

    def descend(edge, orientation):
        last = edge.k
        if last < target:
            return
        steps = _walk(solver, case, last, edge.d, limit, step, False, previous=peak)
        for point, _ in steps:
            if not (0 < point.k < last and point.slope < 0):
                raise ArithmeticError("Reversal on a descending flank")
            yield replace(point, slope=orientation * point.slope)
            last = point.k
            if last < target:
                return
        raise ArithmeticError("Flank exceeded its step budget")

    return [*reversed(list(descend(left, -1))), *arc, *descend(right, 1)]


def walk(solver, case, k, d, *, limit, step=None):
    """Continue a fixed-order port equilibrium in scaled log stiffness."""
    for pt, info in _walk(solver, case, k, d, limit, step, False):
        yield pt.k, pt.d, info


def branch(solver, case, k, d, *, bounds, limit=150, step=None):
    """Start at the lower bound or inside it, following k upwards until the first exit.

    Include the bracketing step outside the interval. Raise on budget exhaustion
    so that an unfinished trace is never interpreted as absence of solutions.
    """
    lo, hi = bounds
    if not 0 < lo <= k < hi < np.inf or limit < 1:
        raise ValueError("Require a positive stiffness window, start inside it and a step budget")
    for i, (pt, _) in enumerate(_walk(solver, case, k, d, limit, step, True)):
        yield pt
        if i and (pt.k <= lo or pt.k >= hi):
            return
    raise ArithmeticError("Stiffness trace did not exit within the step budget")


def crossing(solver, case, target, left, right):
    """Correct one bracketed intersection. 半开区间只计入终点。"""
    k0, d0 = left
    k1, d1 = right
    if not (k0 < target <= k1 or k0 > target >= k1):
        return None
    if target == k1:
        return correct(solver, case.law(target), case.order, d1, omega=case.omega, verify_only=True)
    seed = d0 + (d1 - d0) * ((target - k0) / (k1 - k0))
    out = correct(
        solver,
        case.law(target),
        case.order,
        seed,
        omega=case.omega,
        krylov_order=case.crossing_krylov,
        max_err=case.crossing_tol,
    )
    # Use the same scaled chart as the corrector, even for a fully open contact.
    width = SCALE * np.log(k1 / k0)
    if not np.linalg.norm(out.displacement - seed) <= np.hypot(np.linalg.norm(d1 - d0), width):
        raise ArithmeticError("Fixed-k correction left the local bracket")
    chord = d1 - d0
    length2 = np.vdot(chord, chord).real + width**2
    along = np.vdot(chord, out.displacement - d0).real + width * SCALE * np.log(target / k0)
    if not length2 > 0 or not -1e-6 <= along / length2 <= 1 + 1e-6:
        raise ArithmeticError("Corrected root is outside the projected chord")
    return out


def trace(case, *, limit=150, step=None):
    """Take two bracketed crossings in arclength order. Retain the independent checks."""
    fe, v, loads = chain(4)
    solver = ContactHarmonics(fe, v, loads)
    d = None
    for k in case.ramp:
        d = correct(solver, case.law(k), case.order, d, omega=case.omega).displacement

    rows, roots = [], []
    amplitude = forcing(case.order)[0][1]
    left = k, d
    for index, (k, d, info) in enumerate(walk(solver, case, k, d, limit=limit, step=step)):
        law = case.law(k)
        out = correct(solver, law, case.order, d, omega=case.omega)
        cycle = contact_cycle(law, out.displacement)
        work = _work(fe, loads, case.omega, amplitude, out, cycle)
        delta = np.max(abs(d - out.displacement))
        checks = [delta, work["work_defect"], work["harmonic_defect"], out.field_residual]
        if not all(value <= 1e-8 for value in checks):
            raise ArithmeticError("Port path failed the fixed-k or work recheck")
        rows.append(
            dict(
                order=case.order,
                index=index,
                k=k,
                norm=info.scaled_residual,
                section=info.constraint_error,
                attempts=info.attempts,
                shift=delta,
                field=out.field_residual,
                slip=cycle.sliding_fraction,
                loss=cycle.loss,
                **work,
            )
        )
        root = crossing(solver, case, case.target, left, (k, d))
        left = k, d
        if root is not None:
            roots.append(root)
            if len(roots) == 2:
                if np.max(abs(roots[0].displacement - roots[1].displacement)) <= 1e-7:
                    raise ArithmeticError("Crossings converged to the same discrete root")
                return rows, roots
    raise ArithmeticError("Did not bracket both crossings within the step budget")


def check_orders(case, roots, orders):
    """Independently restart at each requested order, including failed solves."""
    from nhp.local import SolverError

    fe, v, loads = chain(4)
    solver = ContactHarmonics(fe, v, loads)
    law = case.law(case.target)
    rows = []
    for h in [case.order, *orders]:
        pair = []
        for side, base in zip(("out", "return"), roots, strict=True):
            row = dict(
                base=case.order,
                order=h,
                side=side,
                k=case.target,
                preload=case.preload,
                passed=False,
                port=None,
                field=None,
                work=None,
                peak=None,
                opened=None,
                slip=None,
                loss=None,
                separation=None,
                error="",
            )
            rows.append(row)
            try:
                out = (
                    base
                    if h == case.order
                    else correct(
                        solver,
                        law,
                        h,
                        np.pad(base.displacement, ((0, h - case.order), (0, 0))),
                        omega=case.omega,
                    )
                )
                cycle = contact_cycle(law, out.displacement)
                work = _work(fe, loads, case.omega, forcing(h)[0][1], out, cycle)
                row.update(
                    port=out.port_error,
                    field=out.field_residual,
                    work=max(work["work_defect"], work["harmonic_defect"]),
                    peak=cycle.normal_peak,
                    opened=cycle.open_fraction,
                    slip=cycle.sliding_fraction,
                    loss=cycle.loss,
                )
                if not (row["field"] <= 1e-8 and row["work"] <= 1e-8):
                    raise ArithmeticError("Fixed-k field or work check failed")
                row["passed"] = True
                pair.append(out.displacement)
            except (ArithmeticError, SolverError) as exc:
                row["error"] = str(exc)
        if len(pair) == 2:
            for row in rows[-2:]:
                row["separation"] = np.max(abs(pair[0] - pair[1]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=CASES, default=31)
    parser.add_argument("--orders", nargs="+", type=int, default=[])
    parser.add_argument("--step", type=float, help="Arc length in scaled coordinates")
    args = parser.parse_args()
    case = CASES[args.case]
    if args.orders and (min(args.orders) <= case.order or max(args.orders) > 127):
        parser.error("Use enrichment orders above the base order and at most 127")
    with record("contact-branch", vars(args)) as folder:
        rows, roots = trace(case, step=args.step)
        write_csv(folder / "branch.csv", rows)
        checks = check_orders(case, roots, args.orders)
        write_csv(folder / "roots.csv", checks)
        print(f"{len(rows)} arc steps, {sum(not r['passed'] for r in checks)} failed root checks")


if __name__ == "__main__":
    main()
