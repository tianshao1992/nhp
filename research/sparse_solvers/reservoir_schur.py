"""气藏主子块 / Compare complete layer separators on the same fixed exterior."""

import argparse
from time import perf_counter

import numpy as np

from nhp.fem import layer_partition
from nhp.tools.Results import write_csv
from research.sparse_solvers.m3e import manufactured, matrix
from research.sparse_solvers.reservoir import neighborhood, node_graph
from research.sparse_solvers.run import record
from research.sparse_solvers.schur import cache_cases, measure

METHODS = ("Nodal", "SuperLU", "SuperLU-Symmetric", "Schur", "Schur-Principal")


def study(
    a,
    seed,
    radius,
    *,
    parts,
    loads,
    methods,
    max_nodes,
    repeat,
    rtol,
    maxiter,
    cache_kib=(0,),
    probe=False,
    pilot=False,
    batch_size=(1,),
    pack=False,
):
    requested = cache_cases(methods, cache_kib, pilot, batch_size, pack=pack)
    block, nodes, cut = neighborhood(a, seed, radius, max_nodes=max_nodes)
    # Match all load columns in reservoir.py, even as the batch grows.
    system = manufactured(f"guenda11m-fixed-{seed}-r{radius}", block, loads=loads)
    start = int(np.searchsorted(nodes, seed))
    cases = [(m, 0, "none", 0, False, 1) for m, _, _, _ in requested if not m.startswith("Schur")]
    cases.extend(
        (m, p, origin, kib, calibrate, width)
        for p in parts
        for origin in ("seed", "peripheral")
        for m, kib, calibrate, width in requested
        if m.startswith("Schur")
    )
    for trial in range(repeat + 1):
        i = trial % len(cases)
        for method, count, origin, kib, calibrate, width in cases[i:] + cases[:i]:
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
            row = measure(
                system,
                labels,
                None,
                count,
                method,
                trial,
                rtol,
                maxiter,
                probe=probe,
                cache_kib=kib,
                pilot=calibrate,
                batch_size=width,
                pack=pack,
            )
            yield dict(
                seed=seed,
                radius=radius,
                cut_nnz=cut,
                origin=origin,
                imbalance=balance,
                partition_ms=partition_ms,
                cold_ms=partition_ms + row["total_ms"],
                cold_verified_ms=partition_ms + row["verified_ms"],
                **row,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1908733])
    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--max-nodes", type=int, default=10000)
    parser.add_argument("--parts", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--cache-kib", type=int, nargs="+", default=[0])
    parser.add_argument("--pilot", action="store_true", help="Also try pilot cache selection")
    parser.add_argument("--pack", action="store_true", help="Group active interface loads together")
    parser.add_argument("--probe", action="store_true", help="Time warmed interface actions")
    parser.add_argument("--loads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, nargs="+", default=[1])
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
                    f"{row['policy']} {row['cache_kib']} KiB batch={row['batch_size']} "
                    f"{row['cold_verified_ms']:.2f} ms {row['steps']} it "
                    f"{'OK' if row['passed'] else 'MISS'}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
