"""H8 悬臂梁 / Scalar vs nodal multigrid on identical loads and geometry."""

import argparse

from nhp.tools.Results import write_csv
from research.sparse_solvers.run import bench, record
from research.sparse_solvers.schur import beam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--loads", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=1500)
    parser.add_argument(
        "--manufactured", action="store_true", help="Use b=A x* without a global LU"
    )
    args = parser.parse_args()
    if min(args.nx, args.width, args.maxiter, args.repeat) < 1 or not 0 < args.rtol < 1:
        parser.error("Use positive counts and 0 < rtol < 1")
    device = "GPU" if args.device == "cuda" else "CPU"
    methods = [f"{device}-{name}" for name in ("Nodal", "V", "Elastic3", "Elastic6")]
    with record("elasticity", vars(args)) as directory:
        system, modes = beam(args.nx, args.width, args.loads, args.manufactured)
        rows = []
        for row in bench(system, methods, args.repeat, args.maxiter, args.rtol, modes=modes):
            rows.append(row)
            write_csv(directory / "elasticity.csv", rows)


if __name__ == "__main__":
    main()
