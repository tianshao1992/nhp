"""同点导数核验与配对计时 / Derivative checks and paired CPU measurements."""

from copy import deepcopy
from functools import partial
from statistics import median
from time import perf_counter_ns

import torch

from nhp import HarmonicBalance, HBConfig, NewtonSolver


def _relative(a, b):
    """对称相对差 / Frobenius difference scaled by the larger norm."""
    scale = max(a.norm().item(), b.norm().item())
    return (a - b).norm().item() / scale if scale else 0.0


def _projection(aft, q, direction=None):
    # 每次重建切线，禁止复用上一次计时的缓存 / Rebuild even at the same q.
    aft.process(q)
    f, jac = aft.get_vector(), aft.get_jacobian()
    if direction is None:
        return f.detach(), jac.detach()
    return f.detach(), jac.detach(), aft.get_jacobian(vec2=direction).detach()


def _central_jacobian(aft, q, step):
    """按列差分投影力 / Only evaluate F at q ± h eᵢ. No derivative calls."""

    def force(state):
        aft.process(state)
        return aft.get_vector().detach()

    offsets = step * torch.eye(q.numel(), dtype=q.dtype)
    columns = [(force(q + d) - force(q - d)) / (2 * step) for d in offsets]
    return torch.stack(columns, dim=-1)


def _measure(name, tasks, repeat):
    """预热后交替顺序 / Alternate AB and BA, retaining every measurement."""
    records = []
    for stage, functions in tasks.items():
        for run in range(-2, repeat):
            for method in functions if run % 2 == 0 else reversed(functions):
                start = perf_counter_ns()
                functions[method]()
                elapsed = (perf_counter_ns() - start) / 1e6
                if run >= 0:
                    records.append(
                        dict(case=name, stage=stage, method=method, run=run + 1, ms=elapsed)
                    )
    return records


def compare(name, model, fl, fn, omega, harmonics, samples, *, repeat):
    """两条求解路径独立启动，导数都在同一个 q 上比较 / Use one state for both tangents."""
    row = dict(
        case=name,
        omega=omega,
        H=harmonics,
        Nf=model.Nf,
        Nt=samples,
        integration=getattr(fn, "integration", "aft"),
        repeat=repeat,
    )
    solvers, projections, solutions = {}, {}, {}
    for method in ("analytic", "ad"):
        config = HBConfig(harmonics=harmonics, samples=samples, derivatives=method)
        problem = HarmonicBalance(model, fl, deepcopy(fn), config)
        solver = NewtonSolver(problem, max_iter=30, max_err=1e-11)
        solvers[method] = solver
        projections[method] = problem.aft
        solutions[method] = solver.solve_w_X(omega)
        row[f"{method}_iterations"] = solver.last_info.iterations
        row[f"{method}_residual"] = solver.last_info.residual_norm

    q = solutions["analytic"]
    if not q.norm().item():
        raise ValueError("the relative FD step needs a nonzero response")
    row["rel_q"] = _relative(q, solutions["ad"])
    direction = torch.cos(0.71 * torch.arange(q.numel(), dtype=q.dtype)).reshape_as(q)
    direction[:, model.Nf : 2 * model.Nf] = 0  # 直流正弦占位 / zero DC sine slots
    direction /= direction.norm()
    analytic = _projection(projections["analytic"], q, direction)
    ad = _projection(projections["ad"], q, direction)
    for quantity, a, b in zip(("F", "J", "DvJ"), analytic, ad, strict=True):
        row[f"rel_{quantity}"] = _relative(a, b)
        row[f"max_abs_{quantity}"] = (a - b).abs().max().item()

    # 接触极窄时常规差分可能跨越切换面 / A stencil may cross a contact transition.
    for power in (6, 9):
        step = 10.0 ** (-power) * q.norm().item()
        fd = _central_jacobian(projections["ad"], q, step)
        row[f"fd_step_{power}"] = step
        row[f"analytic_fd_{power}"] = _relative(analytic[1], fd)
        row[f"ad_fd_{power}"] = _relative(ad[1], fd)

    tasks = {
        "J": {key: partial(_projection, a, q) for key, a in projections.items()},
        "DvJ": {key: partial(_projection, a, q, direction) for key, a in projections.items()},
        "solve": {key: partial(s.solve_w_X, omega) for key, s in solvers.items()},
        "FD": {"central": partial(_central_jacobian, projections["ad"], q, row["fd_step_6"])},
    }
    timings = _measure(name, tasks, repeat)
    for stage, functions in tasks.items():
        for method in functions:
            row[f"{method}_{stage}_ms"] = median(
                t["ms"] for t in timings if t["stage"] == stage and t["method"] == method
            )
        if stage != "FD":
            row[f"speedup_{stage}"] = row[f"ad_{stage}_ms"] / row[f"analytic_{stage}_ms"]
    return row, timings
