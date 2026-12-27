"""定频端口折返 / Follow a stiffness fold and recheck both crossings at fixed kₙ."""

import argparse
from dataclasses import dataclass

import numpy as np
import torch

from nhp import HBConfig
from nhp.analysis import contact_cycle
from nhp.continuation import ArcLengthSolver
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

    def law(self, k):
        return Friction((0, 1), 2.0, k, self.preload, 0.3, integration="event")


# 短加载路径只定位起点。The branch beyond the turn is unknown to the predictor.
CASES = {
    7: Case(7, 0.0, 1315.0, 2.5e-5, (10, 17.78, 31.62, 100, 1000, 1155, 1241, 1286, 1308)),
    31: Case(
        31, 0.15, 570.0, 1.25e-5, (10, 31.62, 42.17, 56.23, 100, 177.83, 316.23, 562.34, 568.7)
    ),
}


def forcing(order):
    cfg = HBConfig(order, max(128, 4 * order), "analytic")
    b = np.zeros((order + 1, 2), complex)
    b[1] = [1.0, -1j]
    return b, cfg


class _Path:
    """Adapt the real port equation to the existing pseudo-arclength corrector."""

    timing_hook = None
    device = "cpu"

    def __init__(self, solver, case):
        self.case = case
        b, cfg = forcing(case.order)
        _, _, _, G, g = solver._project(OMEGA, b, cfg, None)
        self.eq = _PortEquation(G, g, case.law(case.target), cfg, True, None)
        self.size = self.eq.free.size

    @staticmethod
    def scalar(value):
        return torch.as_tensor(value, dtype=torch.float64)

    def equations(self, state, jacobian):
        y = state.numpy().ravel()
        k = np.exp(y[-1] / SCALE)
        q = y[:-1].reshape(-1, 2, 2)
        proj = prepare(self.case.law(k), q, None)
        f = proj.force.reshape(-1, 4, 1)
        r = y[:-1] + (self.eq.blocks @ f).ravel() - self.eq.free
        j = None
        if jacobian:
            # 输入列 [d, kₜ, kₙ, P, μ]。Chain rule for the final coordinate α log kₙ.
            df = proj.jacobian.reshape(len(q), 4, -1)
            jd = (self.eq.blocks @ df[:, :, : q.size]).reshape(q.size, q.size) + np.eye(q.size)
            dk = (self.eq.blocks @ df[:, :, -3:-2]).ravel() * (k / SCALE)
            j = torch.from_numpy(np.column_stack((jd, dk)))[None]
        return torch.from_numpy(r)[None], j


def correct(solver, law, order, seed):
    b, cfg = forcing(order)
    return solver.solve(
        OMEGA, b, law, cfg, initial=seed, reuse_state=True, polish=True, port_atol=2e-10
    )


def trace(case, *, limit=150, step=None):
    """Take two bracketed crossings in arclength order. Retain the independent checks."""
    fe, v, loads = chain(4)
    solver = ContactHarmonics(fe, v, loads)
    d = None
    for k in case.ramp:
        d = correct(solver, case.law(k), case.order, d).displacement

    path = _Path(solver, case)
    arc = ArcLengthSolver(path, case.step if step is None else step, max_err=1e-11)
    y = torch.from_numpy(np.r_[_pairs(d), SCALE * np.log(k)])[None]
    rows, roots = [], []
    amplitude = forcing(case.order)[0][1]
    for index in range(limit):
        last_k, last_d = k, d
        y = arc._advance(y, path.equations, torch.ones_like(y), 1.0, lambda _: True, ("kn",))
        k = np.exp(y[0, -1].item() / SCALE)
        d = path.eq.phasor(y[0, :-1].numpy())
        d[0] = d[0].real
        law = case.law(k)
        out = correct(solver, law, case.order, d)
        cycle = contact_cycle(law, out.displacement)
        work = _work(fe, loads, OMEGA, amplitude, out, cycle)
        delta = np.max(abs(d - out.displacement))
        checks = [delta, work["work_defect"], work["harmonic_defect"], out.field_residual]
        if not all(value <= 1e-8 for value in checks):
            raise ArithmeticError("Port path failed the fixed-k or work recheck")
        rows.append(
            dict(
                order=case.order,
                index=index,
                k=k,
                norm=arc.last_info.scaled_residual,
                section=arc.last_info.constraint_error,
                attempts=arc.last_info.attempts,
                shift=delta,
                field=out.field_residual,
                slip=cycle.sliding_fraction,
                loss=cycle.loss,
                **work,
            )
        )
        if (last_k < case.target <= k) or (last_k > case.target >= k):
            # 在相邻两点之间插值，再独立校正。No claim about uniqueness or stability.
            seed = last_d + (d - last_d) * ((case.target - last_k) / (k - last_k))
            root = correct(solver, case.law(case.target), case.order, seed)
            if np.linalg.norm(root.displacement - seed) > np.linalg.norm(d - last_d):
                raise ArithmeticError("Fixed-k correction left the local bracket")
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
                        solver, law, h, np.pad(base.displacement, ((0, h - case.order), (0, 0)))
                    )
                )
                cycle = contact_cycle(law, out.displacement)
                work = _work(fe, loads, OMEGA, forcing(h)[0][1], out, cycle)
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
