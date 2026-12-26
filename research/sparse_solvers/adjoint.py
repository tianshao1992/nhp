"""H8 测点误差 / Compare stricter primal solves and reusable dual responses."""

import argparse
from time import perf_counter

import numpy as np
from scipy.sparse import issparse

from nhp.fem import PCG, accurate_residual
from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record
from research.sparse_solvers.schur import beam

METHODS = {"V": "amg", "Elastic6": "elastic"}


def corrected(a, b, c, x, z):
    """C x + Zᵀ(b − A x). 仅修正测点，原始位移场 x 保持不变。"""
    return c @ x + z.T @ (b - a @ x)


def collocated(solver, loads, *, rtol=1e-8, goal=1e-6, maxiter=1500, corrections=2):
    """Yield primal fields before and after selected corrections for C = Fᵀ.

    Only for a few collocated real ports. XᵀR estimates the linear error term,
    not the quadratic remainder. 必须独立核验测点，特别是遗漏弱模态时。
    """
    f = np.asarray(loads)
    if f.ndim != 2 or not f.size or f.dtype.kind not in "fiu" or not np.all(f.any(axis=0)):
        raise ValueError("Expected a dense panel of nonzero loads")
    f = f.astype(float, copy=False)
    if not 0 < goal < 1 or not isinstance(corrections, int) or corrections < 0:
        raise ValueError("Expected 0 < goal < 1 and a nonnegative correction limit")
    x = np.empty(f.shape)
    steps = np.zeros(f.shape[1], dtype=int)
    solved = True
    for j, force in enumerate(f.T):
        out = solver.solve(force, rtol=rtol, maxiter=maxiter)
        x[:, j], steps[j] = out.x, out.steps
        solved &= out.converged

    def norm(y):
        return np.linalg.norm(y, axis=0)

    scale = solver.scale[:, None]
    for sweep in range(corrections + 1):
        r = accurate_residual(solver.host, x, f)
        raw, scaled = norm(r) / norm(f), norm(scale * r) / norm(scale * f)
        update = x.T @ r
        size = norm(f.T @ x + update)
        eta = np.divide(norm(update), size, out=np.full_like(size, np.inf), where=size > 0)
        balanced = bool(solved and raw.max() <= rtol and scaled.max() <= rtol)
        yield (
            x.copy(),
            dict(
                steps=steps.copy(),
                estimate=eta.copy(),
                residual=raw,
                scaled=scaled,
                balanced=balanced,
            ),
        )
        if not balanced or sweep == corrections or not np.isfinite(eta).all():
            return
        # Heuristic safety margin. 每列共享原迭代预算，复用同一预条件器。
        selected = np.flatnonzero((eta > goal / 2) & (steps < maxiter))
        if not len(selected):
            return
        for j in selected:
            tol = min(0.01, 0.1 * goal / eta[j])
            delta = solver.solve(r[:, j], rtol=tol, maxiter=maxiter - int(steps[j]))
            x[:, j] += delta.x
            steps[j] += delta.steps
            solved &= delta.converged


def solve_columns(solver, rhs, rtol, maxiter, *, dual=False):
    """Reuse one hierarchy. Recheck Aᵀ for the dual, including assembly asymmetry."""
    start = perf_counter()
    if issparse(rhs):
        rhs = rhs.toarray()
    if not rhs.shape[1] or not np.all(rhs.any(axis=0)):
        raise ValueError("Relative residuals require nonzero columns")
    x = np.empty_like(rhs, dtype=float)
    steps = 0
    passed = True
    for j, column in enumerate(rhs.T):
        result = solver.solve(column, rtol=rtol, maxiter=maxiter)
        x[:, j] = result.x
        steps += result.steps
        passed &= result.converged
    op = solver.host.T if dual else solver.host
    r = rhs - op @ x
    scale = solver.scale[:, None]

    def relative(u, v):
        return float(np.max(np.linalg.norm(u, axis=0) / np.linalg.norm(v, axis=0)))

    raw, scaled = relative(r, rhs), relative(scale * r, scale * rhs)
    return x, dict(
        ms=1000 * (perf_counter() - start),
        steps=steps,
        residual=raw,
        scaled=scaled,
        passed=bool(passed and raw <= rtol and scaled <= rtol),
    )


def measure(system, modes, method, trial, *, cuda=False, dual_rtol=1e-8, maxiter=1500):
    """Report costs per matrix and load batch, sharing setup only once per route."""
    a, b, c = system.a, system.b, system.observer
    start = perf_counter()
    solver = PCG(
        a,
        cuda=cuda,
        preconditioner=METHODS[method],
        candidates=modes if method == "Elastic6" else None,
    )
    setup = 1000 * (perf_counter() - start)
    # 三组分别从零开始。Rotate order to distribute warm-library costs.
    tasks = [("loose", b, 1e-8), ("strict", b, 1e-12), ("dual", c.T, dual_rtol)]
    solutions, stats = {}, {}
    i = trial % len(tasks)
    for key, rhs, tol in tasks[i:] + tasks[:i]:
        solutions[key], stats[key] = solve_columns(solver, rhs, tol, maxiter, dual=key == "dual")
    x, z = solutions["loose"], solutions["dual"]
    truth = c @ system.reference
    size = np.linalg.norm(truth, axis=0)
    if np.any(size == 0):
        raise ValueError("Relative output error needs nonzero reference sensors")
    for route, keys, evaluate in (
        ("loose", ["loose"], lambda: c @ x),
        ("strict", ["strict"], lambda: c @ solutions["strict"]),
        ("dual", ["dual"], lambda: z.T @ b),
        ("corrected", ["loose", "dual"], lambda: corrected(a, b, c, x, z)),
    ):
        start = perf_counter()
        estimate = evaluate()
        project = 1000 * (perf_counter() - start)
        error = estimate - truth
        output = float(np.max(np.linalg.norm(error, axis=0) / size))
        primal = stats[keys[0]] if route != "dual" else None
        dual = stats["dual"] if "dual" in keys else None
        solve_ms = sum(stats[k]["ms"] for k in keys)
        passed = all(stats[k]["passed"] for k in keys)
        yield dict(
            method=method,
            trial=trial,
            route=route,
            n=a.shape[0],
            loads=b.shape[1],
            sensors=c.shape[0],
            setup_ms=setup,
            dual_ms=dual["ms"] if dual else 0.0,
            primal_ms=primal["ms"] if primal else 0.0,
            project_ms=project,
            total_ms=setup + solve_ms + project,
            steps=sum(stats[k]["steps"] for k in keys),
            primal_residual=primal["residual"] if primal else None,
            primal_scaled=primal["scaled"] if primal else None,
            dual_residual=dual["residual"] if dual else None,
            dual_scaled=dual["scaled"] if dual else None,
            max_abs=float(np.max(abs(error))),
            output=output,
            solves_passed=passed,
            passed=bool(passed and output <= 1e-6),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--loads", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--dual-rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=1500)
    args = parser.parse_args()
    if (
        min(args.nx, args.width, args.loads, args.maxiter, args.repeat) < 1
        or not 0 < args.dual_rtol < 1
    ):
        parser.error("Use positive counts and 0 < dual-rtol < 1")
    with record("adjoint", vars(args)) as folder:
        system, modes = beam(args.nx, args.width, args.loads, manufactured=True)
        rows = []
        for trial in range(args.repeat + 1):
            i = trial % len(args.methods)
            for name in args.methods[i:] + args.methods[:i]:
                for row in measure(
                    system,
                    modes,
                    name,
                    trial,
                    cuda=args.device == "cuda",
                    dual_rtol=args.dual_rtol,
                    maxiter=args.maxiter,
                ):
                    rows.append(row)
                    write_csv(folder / "adjoint.csv", rows)
                    print(
                        f"{trial} {name:9} {row['route']:10} {row['total_ms']:9.2f} ms "
                        f"output={row['output']:.3e} {'OK' if row['passed'] else 'MISS'}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
