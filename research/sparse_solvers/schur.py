"""分区悬臂实体 / Direct, full Jacobi PCG and matrix-free Schur PCG on H8."""

import argparse
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import block_diag
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu, spsolve

from nhp.fem import PCG, SchurPCG
from nhp.fem.schur import _factor
from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record
from research.sparse_solvers.solvers import verified_errors
from research.sparse_solvers.systems import System
from research.sparse_solvers.verification import cantilever

DEFAULT_METHODS = ("SuperLU", "Jacobi", "Schur", "Schur-RBM")
METHODS = (*DEFAULT_METHODS, "Schur-Sparse", "Schur-Principal", "Nodal", "SuperLU-Symmetric")


def partition(nx, width, parts):
    """Integer section planes x = floor(j nx / parts). x=0 is already clamped."""
    if parts < 2 or nx < 2 * parts or width < 1:
        raise ValueError("Choose width >= 1 and at least two elements per subdomain")
    cuts = np.arange(1, parts) * nx // parts
    x = np.arange(1, nx + 1)
    labels = np.searchsorted(cuts, x)
    labels[cuts - 1] = -1
    return np.repeat(labels, 3 * (width + 1) ** 2)


def beam(nx, width, loads, manufactured, *, poisson=0.3, foundation=0.0):
    """Free-corner loads and measured displacements. 压力测试可跳过全局直接分解。"""
    a, modes = cantilever(nx, width, poisson=poisson)
    n = a.shape[0]
    if not 0 <= foundation < np.inf:
        raise ValueError("Expected finite nonnegative nodal spring stiffness")
    if foundation:
        # One grounded x spring at every free node, before any change of frame.
        a = a + sparse.diags(np.tile([foundation, 0.0, 0.0], n // 3))
    tip = csr_matrix((np.ones(3), (np.arange(3), np.arange(n - 1, n - 4, -1))), (3, n))
    if manufactured:
        reference = np.random.default_rng(42).standard_normal((n, loads))
        b = a @ reference
    else:
        b = tip[:loads].T.toarray()
        reference = spsolve(a, b).reshape(n, loads)
        if not np.all(np.linalg.norm(a @ reference - b, axis=0) <= 1e-7):
            raise ArithmeticError("Check full-order cantilever reference")
    return System("H8", a, b, reference, observer=tip), modes


def _probe(solver):
    """Separate warmed operation costs, outside the solve timer."""
    v = np.random.default_rng(42).standard_normal(len(solver.interface))

    def micros(action):
        action(v)
        start = perf_counter()
        for _ in range(8):
            action(v)
        return 1e6 * (perf_counter() - start) / 8

    return micros(solver.operator.matvec), micros(solver._precondition)


def mixed_loads(system, labels, idle, layout):
    """Change the prescribed interface displacements, then permute the same loads."""
    n = system.b.shape[1]
    if not 0 <= idle <= n or layout not in ("first", "last", "spread"):
        raise ValueError("Choose 0 to n idle columns and a valid layout")
    if not idle:
        return system
    x = system.reference.copy()
    x[labels == -1, :idle] = 0
    order = np.arange(n)
    if layout == "last":
        order = np.roll(order, -idle)
    elif layout == "spread":
        slots = np.zeros(n, dtype=bool)
        slots[np.arange(idle) * n // idle] = True
        order[slots], order[~slots] = np.arange(idle), np.arange(idle, n)
    x = x[:, order]
    return System(system.name + "-mixed", system.a, system.a @ x, x, observer=system.observer)


def cache_cases(methods, budgets, pilot=False, batch_size=(1,), *, pack=False):
    """Pair each Schur method with each budget, keeping controls unique."""
    if not budgets or min(budgets) < 0 or len(set(budgets)) != len(budgets):
        raise ValueError("Choose distinct nonnegative cache sizes in KiB")
    if not batch_size or min(batch_size) < 1 or len(set(batch_size)) != len(batch_size):
        raise ValueError("Choose distinct positive batch sizes")
    if pilot and not pack and 1 not in batch_size:
        raise ValueError("Include batch size 1 for first-column calibration")
    return [
        (method, kib, calibrate, width)
        for method in methods
        for kib in (budgets if method.startswith("Schur") else (0,))
        for width in (batch_size if method.startswith("Schur") else (1,))
        for calibrate in ((False, True) if pilot and kib and (pack or width == 1) else (False,))
    ]


def measure(
    system,
    labels,
    modes,
    parts,
    method,
    trial,
    rtol,
    maxiter,
    *,
    probe=False,
    cache_kib=0,
    pilot=False,
    batch_size=1,
    pack=False,
):
    """Time from assembled inputs. A factorization serves all load columns."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    pack = pack and method.startswith("Schur")
    if pilot and not pack and batch_size != 1:
        raise ValueError("First-column calibration models single-vector actions")
    if batch_size < 1 or maxiter < 1 or not 0 < rtol < 1:
        raise ValueError("Check solve limits and batch size")
    a, b = system.a, system.b
    factor_nnz = rank = trace_bytes = coarse_nnz = 0
    interior_nnz = largest_nnz = 0
    cached_bytes = cached_domains = trace_columns = cached_columns = 0
    pilot_steps = forecast = forecast_width = retries = 0
    tune = calibration = 0.0
    policy = "pilot" if pilot else ("shortest" if cache_kib else "none")
    if pilot and pack:
        policy = "active"
    start = perf_counter()
    direct = method in ("SuperLU", "SuperLU-Symmetric")
    if direct:
        # Match the local Schur factors on verified SPD cases. Check the original A below.
        if method == "SuperLU-Symmetric":
            solver = _factor((a + a.T) * 0.5)
        else:
            solver = splu(a.tocsc(), permc_spec="MMD_AT_PLUS_A")
        factor_nnz = solver.nnz
    elif method in ("Jacobi", "Nodal"):
        solver = PCG(a, preconditioner="nodal3" if method == "Nodal" else "jacobi")
    else:
        basis = None
        if method in ("Schur-RBM", "Schur-Sparse"):
            # Six independent rigid motions on each cut, coupled by S.
            traces = np.split(modes[labels == -1], parts - 1)
            if method == "Schur-Sparse":
                basis = sparse.block_diag(traces, format="csr")
            else:
                basis = block_diag(*traces)
            rank = basis.shape[1]
        preconditioner = "principal" if method == "Schur-Principal" else "jacobi"
        solver = SchurPCG(
            a,
            labels,
            preconditioner=preconditioner,
            coarse=basis,
            cache_bytes=0 if pilot else cache_kib * 1024,
        )
        del basis
        factor_nnz = solver.factor_nnz
        sizes = [domain.factor.nnz for domain in solver.domains]
        interior_nnz, largest_nnz = sum(sizes), max(sizes)
        trace_bytes, coarse_nnz = solver.trace_bytes, solver.coarse_factor_nnz
    ready = perf_counter()

    steps = []
    checks = []
    if direct:
        x = solver.solve(b)
    elif method in ("Jacobi", "Nodal"):
        x = np.empty_like(b)
        for j, load in enumerate(b.T):
            out = solver.solve(load, rtol=rtol, maxiter=maxiter)
            x[:, j] = out.x
            checks.append((out.converged, out.residual, out.scaled_residual))
            steps.append(out.steps)
    else:
        split = pilot and not pack and b.shape[1] > 1
        if split:
            # Keep the first solution. Never inspect future convergence before selection.
            first = solver.solve(b[:, 0], rtol=rtol, maxiter=maxiter)
            pilot_steps = int(first.steps[0])
            checks.append((first.converged, first.residual[0], first.scaled_residual[0]))
            steps.append(pilot_steps)
            retries += int(first.restarts[0])
            if first.converged and pilot_steps:
                before = perf_counter()
                forecast = pilot_steps * int(np.count_nonzero(b[:, 1:].any(axis=0)))
                forecast_width = 1
                solver = solver.with_cache(cache_kib * 1024, actions=forecast)
                tune = perf_counter() - before
                calibration = solver.calibration_seconds
        if pilot and pack and b.shape[1] > batch_size:

            def select(counts, remaining):
                nonlocal solver, forecast, forecast_width, pilot_steps, tune, calibration
                before = perf_counter()
                # 仅使用已验收的首批步数，尾批折算为等效工作量。
                pilot_steps = float(np.median(counts))
                forecast_width = min(batch_size, remaining)
                forecast = int(pilot_steps * remaining / forecast_width)
                solver = solver.with_cache(
                    cache_kib * 1024, actions=forecast, batch_size=forecast_width
                )
                tune = perf_counter() - before
                calibration = solver.calibration_seconds
                return solver

            rhs, width = solver._loads(b, rtol, maxiter, batch_size)
            out = solver._packed(rhs, rtol, maxiter, width, select)
        else:
            out = solver.solve(
                b[:, 1:] if split else b,
                rtol=rtol,
                maxiter=maxiter,
                batch_size=batch_size,
                pack=pack,
            )
        retries += int(out.restarts.sum())
        x = np.column_stack((first.x, out.x)) if split else out.x
        checks.append((out.converged, out.residual.max(), out.scaled_residual.max()))
        steps.extend(out.steps.tolist())
        cached_bytes = solver.cached_bytes
        trace_columns = sum(len(d.trace) for d in solver.domains)
        cached = [len(d.trace) for d in solver.domains if d.condensed is not None]
        cached_domains, cached_columns = len(cached), sum(cached)
    done = perf_counter()
    action = precondition = None
    if probe and isinstance(solver, SchurPCG):
        action, precondition = _probe(solver)
    release = perf_counter()
    del solver
    verification = perf_counter()
    total = (done - start) + (verification - release)
    err, accepted = verified_errors(system, x, checks)
    verify = perf_counter() - verification
    # Exact iteration-panel counts only when no column restarts separately.
    actions = None
    if method.startswith("Schur") and not retries:
        used = [n for n in steps if n] if pack else steps
        actions = sum(max(used[i : i + batch_size]) for i in range(0, len(used), batch_size))
    return dict(
        case=system.name,
        n=a.shape[0],
        nnz=a.nnz,
        columns=b.shape[1],
        batch_size=batch_size if method.startswith("Schur") else None,
        packed=pack,
        parts=parts,
        interface=int((labels == -1).sum()),
        method=method,
        coarse_rank=rank,
        factor_nnz=factor_nnz,
        interior_nnz=interior_nnz,
        largest_nnz=largest_nnz,
        coarse_factor_nnz=coarse_nnz,
        trace_bytes=trace_bytes,
        cache_kib=cache_kib,
        policy=policy,
        pilot_steps=pilot_steps,
        forecast_actions=forecast,
        forecast_width=forecast_width,
        iteration_panels=actions,
        iterating_columns=np.count_nonzero(steps) if method.startswith("Schur") else None,
        schur_restarts=retries if method.startswith("Schur") else None,
        calibration_ms=calibration * 1e3,
        tune_ms=tune * 1e3,
        cached_bytes=cached_bytes,
        cached_domains=cached_domains,
        trace_columns=trace_columns,
        cached_columns=cached_columns,
        action_us=action,
        precondition_us=precondition,
        trial=trial,
        rtol=rtol,
        maxiter=maxiter,
        steps=sum(steps),
        capped=steps.count(maxiter),
        setup_ms=(ready - start + tune) * 1e3,
        solve_ms=(done - ready - tune) * 1e3,
        total_ms=total * 1e3,
        verify_ms=verify * 1e3,
        verified_ms=(total + verify) * 1e3,
        **err,
        passed=bool(accepted and max(err["residual"], err["scaled_residual"]) <= rtol),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--parts", type=int, nargs="+", default=[4])
    parser.add_argument("--loads", type=int, default=3)
    parser.add_argument("--batch-size", type=int, nargs="+", default=[1])
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--cache-kib", type=int, nargs="+", default=[0])
    parser.add_argument("--pilot", action="store_true", help="Also try pilot cache selection")
    parser.add_argument("--pack", action="store_true", help="Group active interface loads together")
    parser.add_argument("--idle", type=int, default=0, help="Manufactured zero-trace columns")
    parser.add_argument("--layout", choices=("first", "last", "spread"), default="first")
    parser.add_argument(
        "--probe", action="store_true", help="Time separate Schur and preconditioner actions"
    )
    parser.add_argument("--manufactured", action="store_true", help="Use b = A x* for reference")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=1500)
    args = parser.parse_args()
    cases = cache_cases(args.methods, args.cache_kib, args.pilot, args.batch_size, pack=args.pack)
    if not 0 <= args.idle <= args.loads or (args.idle and not args.manufactured):
        parser.error("--idle requires --manufactured and a count no larger than --loads")
    if args.loads < 1 or (not args.manufactured and args.loads > 3):
        parser.error("Use 1 to 3 tip loads or --manufactured with a positive count")
    if min(args.parts) < 2 or args.nx < 2 * max(args.parts) or args.width < 1:
        parser.error("Use width >= 1 and 2 <= parts <= nx/2")
    if args.repeat < 1 or args.maxiter < 1 or not 0 < args.rtol < 1:
        parser.error("Use positive counts and 0 < rtol < 1")

    if not args.manufactured or any(m.startswith("SuperLU") for m in args.methods):
        print("This run includes global sparse factorization", flush=True)
    if "Schur-RBM" in args.methods:
        size = 8 * 3 * (args.width + 1) ** 2 * 6 * (max(args.parts) - 1) ** 2
        print(f"Largest dense trace basis: {size / 2**20:.1f} MiB per copy", flush=True)
    with record("schur", vars(args)) as directory:
        original, modes = beam(args.nx, args.width, args.loads, args.manufactured)
        rows = []
        for parts in args.parts:
            labels = partition(args.nx, args.width, parts)
            system = mixed_loads(original, labels, args.idle, args.layout)
            for trial in range(args.repeat + 1):
                i = trial % len(cases)
                for method, kib, pilot, width in cases[i:] + cases[:i]:
                    row = measure(
                        system,
                        labels,
                        modes,
                        parts,
                        method,
                        trial,
                        args.rtol,
                        args.maxiter,
                        probe=args.probe,
                        cache_kib=kib,
                        pilot=pilot,
                        batch_size=width,
                        pack=args.pack,
                    )
                    rows.append(row)
                    write_csv(directory / "schur.csv", rows)
                    print(
                        f"{parts} {trial} {method:10} {row['policy']} {kib} KiB "
                        f"batch={row['batch_size']} {row['verified_ms']:9.2f} ms "
                        f"{row['steps']:5} it r={row['residual']:.2e} "
                        f"output={row['output']:.2e} {'OK' if row['passed'] else 'MISS'}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
