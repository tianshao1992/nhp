"""工业静力与传热 / Time SPD solves, keeping supplied and manufactured loads distinct."""

import argparse

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.tools.Results import write_csv
from research.sparse_solvers.industrial_data import FOLDER, RAIL, SUITE, rail, source, suite
from research.sparse_solvers.run import bench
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


def systems(key, width, reference):
    options = dict(width=width, reference=reference)
    if key == "max":
        from research.sparse_solvers import max_stand

        for args in max_stand.systems():
            yield problem(*args, **options)
    elif key.startswith("rail-"):
        yield problem(key, *rail(int(key[5:])), **options)
    else:
        data = suite(key)
        if key == "gyro":
            aux = data["aux"]
            yield problem(key, data["A"], aux["B"], aux["C"], **options)
        else:
            yield problem(key, data["A"], data.get("b"), **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", choices=CASES, nargs="+")
    parser.add_argument("--methods", nargs="+", default=["CPU-J"])
    parser.add_argument("--reference", choices=["SuperLU", "PARDISO-8", "cuDSS"], default="SuperLU")
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=1500)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--download", action="store_true", help="Fetch inputs only, then exit")
    args = parser.parse_args()
    if args.maxiter < 1 or not 0 < args.rtol < 1:
        parser.error("Use a positive iteration limit and 0 < rtol < 1")
    for key in args.cases:
        if args.download:
            if key == "max":
                from research.sparse_solvers import max_stand

                max_stand.download()
            else:
                source(key.replace("rail-", "fenics_rail_"), download=True)
            continue
        for system in systems(key, args.width, args.reference):
            rows = []
            tag = f"{system.name}-x{args.width}-{args.maxiter}-{args.rtol:g}"
            for row in bench(system, args.methods, args.repeat, args.maxiter, args.rtol):
                row["reference"] = "manufactured" if key in NO_LOAD else args.reference
                rows.append(row)
                write_csv(FOLDER / f"{tag}.csv", rows)


if __name__ == "__main__":
    main()
