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
from research.sparse_solvers.solvers import errors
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


def cache_cases(methods, budgets):
    """Pair each Schur method with each budget, keeping controls unique."""
    if not budgets or min(budgets) < 0 or len(set(budgets)) != len(budgets):
        raise ValueError("Choose distinct nonnegative cache sizes in KiB")
    return [
        (method, kib)
        for method in methods
        for kib in (budgets if method.startswith("Schur") else (0,))
    ]


def measure(
    system, labels, modes, parts, method, trial, rtol, maxiter, *, probe=False, cache_kib=0
):
    """Time from assembled inputs. A factorization serves all load columns."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    a, b = system.a, system.b
    factor_nnz = rank = trace_bytes = coarse_nnz = 0
    interior_nnz = largest_nnz = 0
    cached_bytes = cached_domains = trace_columns = cached_columns = 0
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
            a, labels, preconditioner=preconditioner, coarse=basis, cache_bytes=cache_kib * 1024
        )
        del basis
        factor_nnz = solver.factor_nnz
        sizes = [domain.factor.nnz for domain in solver.domains]
        interior_nnz, largest_nnz = sum(sizes), max(sizes)
        trace_bytes, coarse_nnz = solver.trace_bytes, solver.coarse_factor_nnz
        cached_bytes = solver.cached_bytes
        trace_columns = sum(len(d.trace) for d in solver.domains)
        cached = [len(d.trace) for d in solver.domains if d.condensed is not None]
        cached_domains, cached_columns = len(cached), sum(cached)
    ready = perf_counter()

    steps = []
    accepted = True
    if direct:
        x = solver.solve(b)
    elif method in ("Jacobi", "Nodal"):
        x = np.empty_like(b)
        for j, load in enumerate(b.T):
            out = solver.solve(load, rtol=rtol, maxiter=maxiter)
            x[:, j] = out.x
            accepted &= out.converged
            steps.append(out.steps)
    else:
        out = solver.solve(b, rtol=rtol, maxiter=maxiter)
        x, accepted = out.x, out.converged
        steps = out.steps.tolist()
    done = perf_counter()
    action = precondition = None
    if probe and isinstance(solver, SchurPCG):
        action, precondition = _probe(solver)
    release = perf_counter()
    del solver
    release_ms = 1000 * (perf_counter() - release)
    err = errors(system, x)
    return dict(
        case=system.name,
        n=a.shape[0],
        nnz=a.nnz,
        columns=b.shape[1],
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
        setup_ms=(ready - start) * 1e3,
        solve_ms=(done - ready) * 1e3,
        total_ms=(done - start) * 1e3 + release_ms,
        **err,
        passed=bool(accepted and max(err["residual"], err["scaled_residual"]) <= rtol),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--parts", type=int, nargs="+", default=[4])
    parser.add_argument("--loads", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--cache-kib", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--probe", action="store_true", help="Time separate Schur and preconditioner actions"
    )
    parser.add_argument("--manufactured", action="store_true", help="Use b = A x* for reference")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=1500)
    args = parser.parse_args()
    cases = cache_cases(args.methods, args.cache_kib)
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
        system, modes = beam(args.nx, args.width, args.loads, args.manufactured)
        rows = []
        for parts in args.parts:
            labels = partition(args.nx, args.width, parts)
            for trial in range(args.repeat + 1):
                i = trial % len(cases)
                for method, kib in cases[i:] + cases[:i]:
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
                    )
                    rows.append(row)
                    write_csv(directory / "schur.csv", rows)
                    print(
                        f"{parts} {trial} {method:10} {kib} KiB {row['total_ms']:9.2f} ms "
                        f"{row['steps']:5} it r={row['residual']:.2e} "
                        f"output={row['output']:.2e} {'OK' if row['passed'] else 'MISS'}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
