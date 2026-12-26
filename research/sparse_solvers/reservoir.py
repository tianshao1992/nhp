"""Guenda 节点邻域与首层预算 / Local solves and symbolic first-level storage."""

import argparse

import numpy as np
from scipy import sparse

from nhp.fem import rigid_body_modes
from nhp.tools.Results import write_csv
from research.sparse_solvers.m3e import guenda_coefficients, manufactured, matrix
from research.sparse_solvers.run import bench, record
from research.sparse_solvers.solvers import elasticity_methods


def _dofs(nodes):
    return (3 * nodes[:, None] + np.arange(3)).ravel()


def neighborhood(a, seed, radius, *, max_nodes):
    """Return full xyz triples in a graph ball. Exterior displacement is fixed to zero."""
    n = a.shape[0] // 3
    if a.shape != (3 * n, 3 * n) or not 0 <= seed < n or radius < 1 or max_nodes < 1:
        raise ValueError("Expected xyz triples, a valid node, positive radius and node budget")
    # Read only the current frontier. No global adjacency list or matrix permutation.
    seen = np.zeros(n, dtype=bool)
    seen[seed] = True
    frontier = np.array([seed])
    size = 1
    for _ in range(radius):
        columns = a[_dofs(frontier)].indices
        adjacent = np.unique(columns // 3)
        frontier = adjacent[~seen[adjacent]]
        if not len(frontier):
            break
        size += len(frontier)
        if size > max_nodes:
            raise MemoryError("Neighborhood exceeds --max-nodes. Reduce radius or review budget")
        seen[frontier] = True
    if size < 2 or size == n:
        raise ValueError("Choose a nontrivial proper neighborhood")
    # 保留对角项，截断外部耦合。Do not take a slice of a global manufactured RHS.
    nodes = np.flatnonzero(seen)
    dofs = _dofs(nodes)
    rows = a[dofs]
    block = rows[:, dofs]
    return block, nodes, rows.nnz - block.nnz


def node_graph(a, chunk=32768):
    """Match the BSR block order used by PyAMG at θ=0 without a full numeric BSR."""
    n = a.shape[0] // 3
    if not n or a.shape != (3 * n, 3 * n) or chunk < 1:
        raise ValueError("Expected xyz triples and a positive chunk size")
    if a.nnz > np.iinfo(np.int32).max or a.indptr.itemsize != 4:
        raise OverflowError("First-level estimate assumes 32-bit CSR indices")
    # Input is the verified canonical CSR without stored zeros from m3e.matrix.
    ptr = np.zeros(n + 1, dtype=a.indptr.dtype)
    parts = []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        local = a[3 * start : 3 * stop].tobsr(blocksize=(3, 3))
        ptr[start + 1 : stop + 1] = ptr[start] + local.indptr[1:]
        parts.append(local.indices.copy())
    indices = np.concatenate(parts)
    return sparse.csr_array((np.ones(len(indices), dtype=bool), indices, ptr), shape=(n, n))


def first_level(a, *, chunk=32768):
    """Count stored blocks of (R A) P. A structural subtotal, never a peak estimate."""
    from pyamg.aggregation import standard_aggregation

    graph = node_graph(a, chunk)
    transfer, _ = standard_aggregation(graph)
    transfer = transfer.astype(bool)
    ra = transfer.T.tocsr() @ graph
    coarse = ra @ transfer

    def bsr(pattern, rows, cols):
        # float64 blocks, one index per block and one pointer per block row + 1.
        return int(pattern.nnz * (8 * rows * cols + 4) + 4 * (pattern.shape[0] + 1))

    result = []
    for k in (3, 6):
        storage = dict(
            fine_bsr=bsr(graph, 3, 3),
            prolongation=bsr(transfer, 3, k),
            restriction=bsr(transfer.T, k, 3),
            ra=bsr(ra, k, 3),
            coarse_bsr=bsr(coarse, k, k),
        )
        result.append(
            dict(
                width=k,
                nodes=graph.shape[0],
                unassigned=graph.shape[0] - transfer.nnz,
                aggregates=coarse.shape[0],
                node_blocks=graph.nnz,
                ra_blocks=ra.nnz,
                coarse_blocks=coarse.nnz,
                **storage,
                subtotal_bytes=sum(storage.values()),
                fine_csr_bytes=a.data.nbytes + a.indices.nbytes + a.indptr.nbytes,
                candidate_bytes=8 * a.shape[0] * k,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full-graph", action="store_true", help="Symbolic counts only. No solve")
    mode.add_argument("--radius", type=int, nargs="+", help="Whole graph shells, no shifts")
    parser.add_argument("--seeds", type=int, nargs="+", help="Zero-based node IDs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--additive", action="store_true", help="Compare additive fine levels")
    parser.add_argument("--block", action="store_true", help="Compare damped xyz smoothing")
    parser.add_argument("--loads", type=int, default=1, help="Sequential loads sharing one setup")
    parser.add_argument("--max-nodes", type=int, default=50000)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=256)
    parser.add_argument("--rtol", type=float, default=1e-8)
    args = parser.parse_args()
    if args.full_graph and (
        args.seeds or args.additive or args.block or args.device != "cpu" or args.loads != 1
    ):
        parser.error("--seeds, --loads, --additive, --block and CUDA select local problems only")
    if (
        min(args.repeat, args.maxiter, args.max_nodes, args.loads, *(args.radius or [])) < 1
        or not 0 < args.rtol < 1
    ):
        parser.error("Use positive counts and 0 < rtol < 1")
    a = matrix("guenda11m")
    with record("reservoir", vars(args)) as directory:
        if args.full_graph:
            counts = first_level(a)
            write_csv(directory / "symbolic.csv", counts)
            for row in counts:
                print(row)
            return

        coefficients = guenda_coefficients()
        methods = elasticity_methods(args.device, args.additive, args.block)
        rows = []
        for seed in args.seeds or [len(coefficients) // 2]:
            for radius in args.radius:
                block, nodes, cut = neighborhood(a, seed, radius, max_nodes=args.max_nodes)
                name = f"guenda11m-fixed-{seed}-r{radius}"
                system = manufactured(name, block, loads=args.loads)
                # 归档第一轴源自编号。This is a candidate space, not measured geometry.
                modes = rigid_body_modes(coefficients[nodes])
                for row in bench(
                    system, methods, args.repeat, args.maxiter, args.rtol, modes=modes
                ):
                    rows.append(dict(seed=seed, radius=radius, cut_nnz=cut, **row))
                    write_csv(directory / "local.csv", rows)


if __name__ == "__main__":
    main()
