"""工业静力与传热 / Time SPD solves, keeping supplied and manufactured loads distinct."""

import argparse

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.tools.Results import write_csv
from research.sparse_solvers.industrial_data import RAIL, SUITE, rail, source, suite
from research.sparse_solvers.run import bench, record
from research.sparse_solvers.solvers import backend
from research.sparse_solvers.systems import System

CASES = [*SUITE, *(f"rail-{n}" for n in RAIL), "max"]
NO_LOAD = {"crankseg_1", "audikw_1", "bmw7st_1", "pwtk", "ct20stif"}


def columns(load, width):
    """Select before densifying: Arcelor has 40,543 sparse RHS columns."""
    if load.ndim == 1:
        load = load.reshape(-1, 1)
    if not 1 <= width <= load.shape[1]:
        raise ValueError("Requested more load cases than supplied")
    indices = np.linspace(0, load.shape[1] - 1, width, dtype=int)
    block = load[:, indices]
    if sparse.issparse(block):
        block = block.toarray(order="F")
    return np.asfortranarray(block, dtype=float)


def problem(name, matrix, load=None, sensor=None, *, width=1, reference="SuperLU"):
    """Use only catalogued SPD cases. 对照解与输入预处理均在计时外。"""
    a = sparse.csr_matrix(matrix, dtype=float)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    n = a.shape[0]
    if a.shape != (n, n) or not np.all(a.diagonal() > 0) or (a - a.T).nnz:
        raise ValueError("Expected a symmetric system with positive diagonal")
    if load is None:
        if name not in NO_LOAD or width != 1:
            raise ValueError("Use manufactured data only for unloaded stiffness matrices")
        ref = np.random.default_rng(42).standard_normal((n, 1))
        return System(name, a, a @ ref, ref)
    b = columns(load, width)
    if reference == "SuperLU":
        # Symmetric ordering, no threshold pivoting: restricted to these SPD benchmarks.
        lu = splu(
            a.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0,
            options={"SymmetricMode": True},
        )
        ref = lu.solve(b)
    else:
        with backend(a, width, reference) as (solve, direct):
            if not direct:
                raise ValueError("Expected a direct reference solve")
            ref = solve(b)
    return System(name, a, b, np.asfortranarray(ref), observer=sensor)


def inputs(key):
    """Read one model without factorization. 可单独检查网格与载荷。"""
    if key == "max":
        from research.sparse_solvers import max_stand

        yield from max_stand.systems()
    elif key.startswith("rail-"):
        yield key, *rail(int(key[5:]))
    else:
        data = suite(key)
        if key == "gyro":
            aux = data["aux"]
            yield key, data["A"], aux["B"], aux["C"]
        else:
            yield key, data["A"], data.get("b"), None


def systems(key, width, reference):
    for args in inputs(key):
        yield problem(*args, width=width, reference=reference)


def measurements(
    cases, methods, *, width=1, reference="SuperLU", repeat=3, maxiter=1500, rtol=1e-8, cooldown=0.0
):
    for key in cases:
        for system in systems(key, width, reference):
            for row in bench(system, methods, repeat, maxiter, rtol, cooldown=cooldown):
                row["reference"] = "manufactured" if key in NO_LOAD else reference
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", choices=[*CASES, "all"], nargs="+")
    parser.add_argument("--methods", nargs="+", default=["CPU-J"])
    parser.add_argument("--reference", choices=["SuperLU", "PARDISO-8", "cuDSS"], default="SuperLU")
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=1500)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--cooldown", type=float, default=0.0, help="Rest after GPU runs (s)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--download", action="store_true", help="Fetch and verify inputs only")
    action.add_argument("--verify", action="store_true", help="Read and check local inputs offline")
    args = parser.parse_args()
    if "all" in args.cases:
        if len(args.cases) != 1 or not (args.download or args.verify):
            parser.error("Use all only with --download or --verify")
        args.cases = CASES
    if args.verify:
        for key in args.cases:
            for name, a, b, c in inputs(key):
                n = a.shape[0]
                if (
                    a.shape != (n, n)
                    or (name in NO_LOAD) != (b is None)
                    or (b is not None and b.shape[0] != n)
                    or (c is not None and c.shape[1] != n)
                ):
                    raise ValueError(f"Inconsistent dimensions or missing load: {name}")
                rhs = "manufactured" if b is None else str(b.shape)
                print(f"{name}: n={n} nnz={a.nnz} RHS={rhs}")
        return
    if args.maxiter < 1 or not 0 < args.rtol < 1:
        parser.error("Use a positive iteration limit and 0 < rtol < 1")
    options = vars(args)
    options.pop("verify")
    if options.pop("download"):
        for key in args.cases:
            if key == "max":
                from research.sparse_solvers import max_stand

                max_stand.download()
            else:
                source(key.replace("rail-", "fenics_rail_"), download=True)
            print(f"SHA-256 OK: {key}")
        return
    with record("industrial", options) as output:
        rows = []
        for row in measurements(**options):
            rows.append(row)
            write_csv(output / "static.csv", rows)


if __name__ == "__main__":
    main()
