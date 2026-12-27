"""Matched clamped T4 beam. Compare explicit CPU CSR and Warp matrix-free Jacobi PCG."""

import argparse
import json
from itertools import permutations
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp
from scipy.linalg import norm

from nhp.fem import PCG
from nhp.fem.warp_t4 import WarpT4
from research.full_annulus.assembly import tetrahedra

MATERIAL = dict(young=210e9, poisson=0.3)


def beam(n):
    """Split each cube into six positive tetrahedra sharing its main diagonal."""
    shape = 2 * n + 1, n + 1, n + 1
    x = np.indices(shape).reshape(3, -1).T / n
    bases = np.arange(len(x)).reshape(shape)[:-1, :-1, :-1].ravel()
    cells = []
    for a, b, c in permutations([(n + 1) ** 2, n + 1, 1]):
        cells.append(bases[:, None] + [0, a, a + b, a + b + c])
    cells = np.vstack(cells)
    invert = np.linalg.det(x[cells[:, 1:]] - x[cells[:, :1]]) < 0
    cells[invert] = cells[invert][:, [0, 2, 1, 3]]
    fixed = np.flatnonzero(np.repeat(x[:, 0] == 0, 3))
    load = np.zeros_like(x)
    load[x[:, 0] == 2, 2] = -1000 / (n + 1) ** 2
    return x, cells, fixed, load.ravel()


def benchmark(n, device, repeat, rtol):
    if n < 1 or repeat < 1:
        raise ValueError("Expected positive size and repeat")
    x, cells, fixed, load = beam(n)
    free = np.setdiff1d(np.arange(x.size), fixed)
    b = load[free]
    start = perf_counter()
    k = tetrahedra(x, cells, **MATERIAL, density=7800).K[free][:, free]
    baseline = PCG(k)
    cpu_setup = perf_counter() - start
    wp.init()
    start = perf_counter()
    op = WarpT4(x, cells, fixed, **MATERIAL, device=device)
    wp.synchronize_device(device)
    warp_setup = perf_counter() - start
    np.testing.assert_array_equal(op.free, free)
    probe = np.random.default_rng(42).standard_normal(len(b))
    reference = k @ probe
    product_error = norm(op.matvec(probe) - reference) / norm(reference)
    if not product_error < 1e-12:
        raise ArithmeticError(f"Stiffness action mismatch: {product_error}")
    times = {"cpu": [], "warp": []}
    attempts = []
    for i in range(repeat + 1):
        solutions = {}
        row = dict(run=i)
        for key in ("cpu", "warp") if i % 2 == 0 else ("warp", "cpu"):
            solver = baseline if key == "cpu" else op
            start = perf_counter()
            result = solver.solve(b, rtol=rtol)
            elapsed = (perf_counter() - start) * 1000
            if i:
                times[key].append(elapsed)
            solutions[key] = result.x
            defect = b - k @ result.x
            raw = norm(defect) / norm(b)
            scaled = norm(baseline.scale * defect) / norm(baseline.scale * b)
            row[key] = dict(
                ms=elapsed,
                steps=int(result.steps),
                residual=raw,
                scaled=scaled,
                work_J=float(b @ result.x),
            )
            if not result.converged or not max(raw, scaled) <= rtol:
                raise ArithmeticError(f"PCG failed independent checks: {row}")
        cpu, warp = solutions["cpu"], solutions["warp"]
        row["relative_error"] = norm(cpu - warp) / norm(cpu)
        row["work_error"] = abs((b @ warp) / (b @ cpu) - 1)
        if not max(row["relative_error"], row["work_error"]) < 10 * rtol:
            raise ArithmeticError(f"Displacement or work mismatch: {row}")
        attempts.append(row)
    return dict(
        size=n,
        device=str(op.device),
        warp_version=wp.__version__,
        nodes=len(x),
        cells=len(cells),
        free_dofs=len(free),
        nnz=k.nnz,
        rtol=rtol,
        repeat=repeat,
        product_error=product_error,
        cpu_setup_ms=cpu_setup * 1000,
        warp_setup_ms=warp_setup * 1000,
        cpu_ms=median(times["cpu"]),
        warp_ms=median(times["warp"]),
        attempts=attempts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-8)
    args = parser.parse_args()
    result = benchmark(args.size, args.device, args.repeat, args.rtol)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
