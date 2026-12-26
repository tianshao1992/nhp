"""气藏主子块 / Compare complete layer separators on the same fixed exterior."""

import argparse
from time import perf_counter

import numpy as np

from nhp.fem import layer_partition
from nhp.tools.Results import write_csv
from research.sparse_solvers.m3e import matrix
from research.sparse_solvers.reservoir import neighborhood, node_graph
from research.sparse_solvers.run import record
from research.sparse_solvers.schur import measure
from research.sparse_solvers.systems import System

METHODS = ("Nodal", "SuperLU", "SuperLU-Symmetric", "Schur", "Schur-Principal")


def study(a, seed, radius, *, parts, loads, methods, max_nodes, repeat, rtol, maxiter):
    block, nodes, cut = neighborhood(a, seed, radius, max_nodes=max_nodes)
    # Keep the same first column as the single-load reservoir study.
    x = np.random.default_rng(42).standard_normal((loads, block.shape[0])).T
    system = System(f"guenda11m-fixed-{seed}-r{radius}", block, block @ x, x)
    start = int(np.searchsorted(nodes, seed))
    cases = [(m, 0, "none") for m in methods if not m.startswith("Schur")]
    cases.extend(
        (m, p, origin)
        for p in parts
        for origin in ("seed", "peripheral")
        for m in methods
        if m.startswith("Schur")
    )
    for trial in range(repeat + 1):
        i = trial % len(cases)
        for method, count, origin in cases[i:] + cases[:i]:
            partition_ms = 0.0
            balance = None
            if count:
                before = perf_counter()
                tags = layer_partition(
                    node_graph(block), count, seed=start, peripheral=origin == "peripheral"
                )
                labels = np.repeat(tags, 3)
                partition_ms = 1000 * (perf_counter() - before)
                sizes = np.bincount(tags[tags >= 0])
                balance = sizes.max() / sizes.mean()
            else:
                labels = np.zeros(block.shape[0], dtype=int)
            row = measure(system, labels, None, count, method, trial, rtol, maxiter)
            yield dict(
                seed=seed,
                radius=radius,
                cut_nnz=cut,
                origin=origin,
                imbalance=balance,
                partition_ms=partition_ms,
                cold_ms=partition_ms + row["total_ms"],
                **row,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1908733])
    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--max-nodes", type=int, default=10000)
    parser.add_argument("--parts", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--loads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=256)
    args = parser.parse_args()
    if min(args.radius, args.max_nodes, args.loads, args.repeat, args.maxiter) < 1:
        parser.error("Use positive counts")
    if min(args.parts) < 2 or not 0 < args.rtol < 1:
        parser.error("Use at least two parts and 0 < rtol < 1")
    a = matrix("guenda11m")
    with record("reservoir-schur", vars(args)) as directory:
        rows = []
        settings = {k: v for k, v in vars(args).items() if k != "seeds"}
        for seed in args.seeds:
            for row in study(a, seed, **settings):
                rows.append(row)
                write_csv(directory / "schur.csv", rows)
                print(
                    f"{seed} {row['trial']} {row['origin']} {row['parts']} {row['method']} "
                    f"{row['cold_ms']:.2f} ms {row['steps']} it "
                    f"{'OK' if row['passed'] else 'MISS'}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
