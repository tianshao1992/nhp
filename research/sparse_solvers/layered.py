"""派生钢轨模型 / Coupled sections from the published FEniCS Rail matrices."""

import argparse
from math import frexp, fsum, inf
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import norm

from nhp.fem import PCG, solve_layers
from nhp.fem.multigrid import multigrid
from nhp.tools.Results import write_csv
from research.sparse_solvers.industrial_data import RAIL, rail
from research.sparse_solvers.run import record


def coupled(a, d, count):
    """Full CSR for PCG and independent residual checks, including end rows."""
    edge = sparse.diags([-1.0, 1.0], [0, 1], shape=(count - 1, count))
    local = sparse.kron(sparse.eye(count), a, format="csr")
    axial = sparse.kron(edge.T @ edge, sparse.diags(d), format="csr")
    return local + axial


def _coupling(a, mass, strength):
    """Distribute a positive multiple of the total section loss over lumped masses."""
    if not 0 < strength < inf or mass.shape != (a.shape[0],):
        raise ValueError("Expected positive finite strength and one mass per node")
    if not np.all((mass > 0) & np.isfinite(mass)):
        raise ValueError("Expected positive finite lumped masses")
    # Diffusion nearly cancels in 1ᵀA1. Summing already rounded row sums can
    # erase the boundary loss and spuriously switch the solve to isolated layers.
    loss, total = fsum(memoryview(a.data)), fsum(memoryview(mass))
    if not (0 < loss < inf and 0 < total < inf):
        raise ValueError("Expected positive finite section loss and total mass")
    # Carry powers of two separately. A very small unit of mass can overflow
    # loss / total even though every final diagonal entry is representable.
    ms, es = frexp(strength)
    ml, el = frexp(loss)
    mt, et = frexp(total)
    mm, em = np.frexp(mass)
    with np.errstate(over="ignore", under="ignore"):
        d = np.ldexp((ms * (ml / mt)) * mm, em + es + el - et)
    if not np.all((d > 0) & np.isfinite(d)):
        raise ArithmeticError("Unrepresentable layer coupling")
    return d


def inputs(n, layers, strength):
    """One nonuniform forcing with seven distinct source patterns, repeated cyclically."""
    a, loads, sensors, mass = rail(n, lumped_mass=True)
    a = a.tocsr()
    a.eliminate_zeros()
    a.sort_indices()
    # Dimensionless coupling parameter. Not a measured rail length or time scale.
    d = _coupling(a, mass, strength)
    b = np.ascontiguousarray(loads.T[np.arange(layers) % loads.shape[1]])
    return a, d, b, sensors


def compare(a, d, b, sensors, *, methods, repeat, rtol, maxiter, threads):
    """Time the direct and iterative methods starting from their assembled inputs."""
    if not methods or methods[0] != "DCT" or set(methods) - {"DCT", "DCT-cuDSS", "CPU-V", "GPU-V"}:
        raise ValueError("Start with DCT and choose known comparison methods")
    full = coupled(a, d, len(b))
    scale = 1 / np.sqrt(full.diagonal())
    load = b.ravel()
    # Net heat can vanish even when individual sources and sinks are large.
    heat = np.abs(load).sum()
    if not 0 < heat < np.inf:
        raise ValueError("Expected nonzero finite heat sources")
    reference = None
    for trial in range(repeat + 1):
        i = trial % len(methods)
        for method in methods[i:] + methods[:i]:
            steps = restarts = 0
            start = perf_counter()
            if method in ("DCT", "DCT-cuDSS"):
                options = (
                    dict(cuda=True) if method == "DCT-cuDSS" else dict(pardiso_threads=threads)
                )
                x = solve_layers(a, d, b, **options).ravel()
                setup_ms = None  # numerical factors and backsolves alternate
                accepted = True
            else:
                cuda = method.startswith("GPU")
                # Independent section V-cycles inside one fully coupled Krylov iteration.
                cycle = multigrid(a, cuda=cuda)
                solver = PCG(
                    full, preconditioner=lambda r: cycle(r.reshape(b.shape).T).T.ravel(), cuda=cuda
                )
                setup_ms = 1e3 * (perf_counter() - start)
                result = solver.solve(load, rtol=rtol, maxiter=maxiter)
                x, steps, restarts = result.x, result.steps, result.restarts
                accepted = result.converged
                del solver, cycle
            total_ms = 1e3 * (perf_counter() - start)
            r = load - full @ x
            raw = norm(r) / norm(load)
            scaled = norm(scale * r) / norm(scale * load)
            passed = bool(accepted and max(raw, scaled) <= rtol)
            y = sensors @ x.reshape(b.shape).T
            if reference is None:
                if method != "DCT" or not passed or not norm(y):
                    raise ArithmeticError("Start with a verified, observable direct reference")
                reference, output = x, y
            # Axial flux cancels globally. Use the transverse heat loss alone.
            loss = (a @ np.ones(a.shape[0])) @ x.reshape(b.shape).sum(axis=0)
            row = dict(
                n=len(load),
                nnz=full.nnz,
                layers=len(b),
                method=method,
                trial=trial,
                steps=steps,
                restarts=restarts,
                setup_ms=setup_ms,
                total_ms=total_ms,
                residual=raw,
                scaled_residual=scaled,
                passed=passed,
                forward=norm(x - reference) / norm(reference),
                output=norm(y - output) / norm(output),
                balance=abs(loss - load.sum()) / heat,
            )
            print(
                f"{trial} {method:6} {total_ms / 1e3:.3f}s {steps} it  r={raw:.3g}  "
                f"output={row['output']:.3g}  {passed}",
                flush=True,
            )
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", type=int, choices=RAIL, default=RAIL[0])
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--methods", nargs="+", choices=["DCT-cuDSS", "CPU-V", "GPU-V"], default=["CPU-V"]
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=200)
    args = parser.parse_args()
    if not (args.layers >= 2 and 0 < args.strength < np.inf and args.repeat >= 1):
        parser.error("Choose at least two coupled layers and one measured trial")
    if not (0 < args.rtol < 1 and args.maxiter >= 1):
        parser.error("Expected positive maxiter and 0 < rtol < 1")
    args.methods = ["DCT", *args.methods]
    with record("layered", vars(args)) as directory:
        data = inputs(args.section, args.layers, args.strength)
        options = {
            k: v for k, v in vars(args).items() if k not in ("section", "layers", "strength")
        }
        rows = []
        for row in compare(*data, **options):
            rows.append(row)
            write_csv(directory / "layered.csv", rows)


if __name__ == "__main__":
    main()
