"""Verify and time resident BSR PCG against scikit-fem/SciPy on clamped solids."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp
from scipy.sparse import diags
from scipy.sparse.linalg import cg, spsolve

from nhp.fem import assemble_h8, assemble_t4
from nhp.fem.warp_static import WarpStatic


def mesh(nx, width, kind):
    x = np.indices((nx + 1, width + 1, width + 1)).reshape(3, -1).T
    grid = np.arange(len(x)).reshape(nx + 1, width + 1, width + 1)
    face = grid[[0, 1, 1, 0], [0, 0, 1, 1], 0]
    cells = grid[:-1, :-1, :-1].reshape(-1, 1) + np.r_[face, face + 1]
    if kind == "T4":
        ring = [1, 2, 3, 7, 4, 5, 1]
        parts = [[0, i, j, 6] for i, j in zip(ring, ring[1:])]
        cells = cells[:, parts].reshape(-1, 4)
    return x, cells


def measure(kind, nx, width, device, repeat):
    x, cells = mesh(nx, width, kind)
    fixed = np.flatnonzero(np.repeat(x[:, 0] == 0, 3))
    free = np.flatnonzero(np.repeat(x[:, 0] != 0, 3))
    b = np.zeros(x.size)
    b[-1] = 1
    f = b[free]
    params = dict(young=1.0, poisson=0.3)
    assemble = assemble_t4 if kind == "T4" else assemble_h8
    tol = 1e-9
    records = []
    for i in range(repeat + 1):
        start = perf_counter()
        a = assemble(x, cells, density=1.0, **params).restrict(free).K
        m = diags(1 / a.diagonal(), format="csr")
        t1 = perf_counter()
        v, info = cg(a, f, M=m, rtol=tol, atol=0.0, maxiter=1500)
        r = np.linalg.norm(a @ v - f)
        t2 = perf_counter()
        if info or not r <= tol:
            raise ArithmeticError(f"SciPy CG failed, {info=} {r=}")
        if i == 0:
            ref = spsolve(a, f)
            if not np.linalg.norm(a @ ref - f) < tol:
                raise ArithmeticError("Unreliable direct reference")
        wp.synchronize_device(device)
        t3 = perf_counter()
        model = WarpStatic(x, cells, fixed, **params, device=device)
        wp.synchronize_device(device)
        t4 = perf_counter()
        result = model.solve(b, rtol=tol)
        wp.synchronize_device(device)
        t5 = perf_counter()
        u = result.x[free]
        independent = np.linalg.norm(a @ u - f)
        errors = [np.linalg.norm(q - ref) / np.linalg.norm(ref) for q in (u, v)]
        tip_error = abs(u[-1] / ref[-1] - 1)
        if not (independent <= 2 * tol and max(*errors, tip_error) <= 1e-7):
            raise ArithmeticError(f"Solution disagreement {independent=} {errors=} {tip_error=}")
        if i:
            records.append(
                dict(
                    scipy_setup_ms=(t1 - start) * 1000,
                    scipy_solve_ms=(t2 - t1) * 1000,
                    warp_setup_ms=(t4 - t3) * 1000,
                    warp_solve_ms=(t5 - t4) * 1000,
                    iterations=result.iterations,
                    residual=result.residual,
                    independent_residual=independent,
                    scipy_residual=r,
                    warp_relative=errors[0],
                    scipy_relative=errors[1],
                    tip_relative=tip_error,
                    tip=float(u[-1]),
                )
            )
    times = {k: median(row[k] for row in records) for k in records[0] if k.endswith("_ms")}
    return dict(
        kind=kind,
        elements=len(cells),
        dofs=x.size,
        free=len(free),
        rtol=tol,
        median=times,
        trials=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--width", type=int, default=6)
    args = parser.parse_args()
    if min(args.repeat, args.nx, args.width) < 1:
        parser.error("Require positive dimensions and repeat")
    wp.init()
    cases = [measure(kind, **vars(args)) for kind in ("T4", "H8")]
    print(json.dumps(dict(device=args.device, warp=wp.__version__, cases=cases), allow_nan=False))


if __name__ == "__main__":
    main()
