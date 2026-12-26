"""H8 悬臂梁 / Scalar vs nodal multigrid on identical loads and geometry."""

import argparse
from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from nhp.tools.Results import write_csv
from research.sparse_solvers.run import bench, record
from research.sparse_solvers.schur import beam
from research.sparse_solvers.solvers import elasticity_methods


def rotate(system, modes, degrees):
    """Express all xyz components in one new frame. 保持物理载荷和测点不变。"""
    axis = np.ones(3) / np.sqrt(3)
    q = Rotation.from_rotvec(np.deg2rad(degrees) * axis).as_matrix()
    t = sparse.kron(sparse.eye(len(modes) // 3), q, format="csr")
    rotated = replace(
        system,
        a=t @ system.a @ t.T,
        b=t @ system.b,
        reference=t @ system.reference,
        observer=system.observer @ t.T,
    )
    return rotated, t @ modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--additive", action="store_true", help="Compare additive fine levels")
    parser.add_argument("--block", action="store_true", help="Compare damped xyz smoothing")
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument(
        "--foundation", type=float, default=0.0, help="Grounded x stiffness per free node"
    )
    parser.add_argument("--rotate", type=float, default=0.0, help="Degrees about (1,1,1)")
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
    if (
        not np.isfinite(args.rotate)
        or not -1 < args.poisson < 0.5
        or not 0 <= args.foundation < np.inf
    ):
        parser.error("Require finite rotation, -1 < poisson < 0.5 and finite nonnegative stiffness")
    methods = elasticity_methods(args.device, args.additive, args.block)
    with record("elasticity", vars(args)) as directory:
        system, modes = beam(
            args.nx,
            args.width,
            args.loads,
            args.manufactured,
            poisson=args.poisson,
            foundation=args.foundation,
        )
        if args.rotate:
            system, modes = rotate(system, modes, args.rotate)
        rows = []
        for row in bench(system, methods, args.repeat, args.maxiter, args.rtol, modes=modes):
            rows.append(
                dict(poisson=args.poisson, foundation=args.foundation, degrees=args.rotate, **row)
            )
            write_csv(directory / "elasticity.csv", rows)


if __name__ == "__main__":
    main()
