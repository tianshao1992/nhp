"""Synthetic H3 dual-tangent Newton scaling with a known coupled solution.

No FE mesh, reduction, field reconstruction or sparse factorization. Provide both
solvers the same perturbed phasors so a dense all-stick start cannot dominate
the timing. Rebuild the reactions and verify the returned branch outside it.
"""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs, phasors


def problem(points):
    """Known solution of a synthetic, densely coupled port equation in µm and N."""
    if points < 3:
        raise ValueError("Use at least three patches for the three history types")
    rng = np.random.default_rng(413)
    law = Law(1.1, 0.7, 0.85, 0.46, 128)
    grid = PhaseGrid(2)
    idx = np.arange(points)
    area = rng.uniform(0.7, 1.3, points)
    area /= area.sum()

    # H3 with continuously varied amplitudes, phases and small higher harmonics.
    q = rng.uniform(-0.012, 0.012, (points, 3, 7))
    q[:, 0, 1] += np.where(idx % 3 == 0, 1.35, 0.22) * rng.uniform(0.9, 1.1, points)
    q[:, 1, 1] += rng.uniform(1.5, 1.9, points)
    q[:, 2, 2] += rng.uniform(0.85, 1.15, points)
    q[:, 2, 1] += rng.uniform(-0.3, 0.3, points)
    q[idx % 3 == 2, 1:] *= 0.04
    force = grid.reaction(q, area, law).reshape(4, -1)

    # Area is O(1/points). Keep local interactions finite with a dense tail.
    distance = np.abs(idx[:, None] - idx)
    kernel = points * (np.eye(points) + 0.11 * 0.75**distance) + 0.04
    block = np.array([[1.0, 0.22, -0.16], [0.22, 1.1, 0.24], [-0.16, 0.24, 0.9]])
    g = 0.05 * np.kron(kernel, block)[None] / (1 + 0.13j * np.arange(4)[:, None, None])
    free = phasors(q).reshape(4, -1) + (g @ force[..., None])[..., 0]
    initial = phasors(q + rng.uniform(-0.003, 0.003, q.shape))
    return JenkinsBalance(g, free, area, law, grid=grid), q, initial


def certify(cpu, q, expected, orbit):
    """Replay the original CPU contact law on the computed, phase-locked grid."""
    x = pairs(orbit.displacement.reshape(cpu.free.shape))
    f = cpu.grid.reaction(x, cpu.area, cpu.law, preload_offset=cpu.preload_offset)
    rhs = cpu.free - (cpu.g @ f.reshape(*cpu.free.shape, 1))[..., 0]
    residual = float(np.max(abs(x - pairs(rhs))))
    difference = float(np.linalg.norm(x - q) / np.linalg.norm(q))
    if not (residual <= 2e-10 and difference <= 1e-8 and 0 < orbit.iterations <= 16):
        raise ArithmeticError(f"Unverified Newton solution: {residual=}, {difference=}")
    np.testing.assert_allclose(orbit.reaction, f, atol=1e-10, rtol=1e-8, equal_nan=False)
    np.testing.assert_allclose(orbit.opened, expected.opened, atol=1e-8, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(orbit.slipped, expected.slipped)
    if not np.max(orbit.defect) < 1e-10:
        raise ArithmeticError("Unclosed tangential history")
    return dict(
        residual_um=residual,
        displacement_relative=difference,
        iterations=int(orbit.iterations),
        open_points=int(np.count_nonzero(orbit.opened)),
        slip_points=int(np.count_nonzero(orbit.slipped)),
        history_N=float(np.max(orbit.defect)),
    )


def benchmark(points, device, repeat, *, compare=False):
    import warp as wp

    from .warp_modes import _decisions, _models

    if repeat < 1:
        raise ValueError("Require a positive repeat count")
    cpu, q, initial = problem(points)
    expected = cpu.orbit(q)
    models = _models(cpu, device, compare, scale=True)
    trials = []
    for i in range(repeat + 1):
        order = list(models) if i % 2 == 0 else list(reversed(models))
        row = dict(order=order, warmup=i == 0)
        for key in order:
            seed = initial.copy()
            if not key.startswith("cpu"):
                wp.synchronize_device(device)
            start = perf_counter()
            orbit = models[key].newton(initial=seed)
            if not key.startswith("cpu"):
                wp.synchronize_device(device)
            elapsed = (perf_counter() - start) * 1000
            row[key] = dict(ms=elapsed, **certify(cpu, q, expected, orbit))
        trials.append(row)
    return dict(
        points=points,
        harmonics=3,
        samples=cpu.law.samples,
        axis=cpu.grid.axis,
        unknowns=int(q.size),
        initial="constructed solution + uniform [-0.003,0.003] um in real Fourier coefficients",
        trials=trials,
        median_ms={key: median(t[key]["ms"] for t in trials[1:]) for key in models},
        **_decisions(models),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--compare", action="store_true", help="Compare optional acceleration paths"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Require a positive repeat count")
    results = []
    for points in (16, 128, 512):
        print("Synthetic dual-tangent patches", points, flush=True)
        results.append(benchmark(points, args.device, args.repeat, compare=args.compare))
    print(json.dumps(dict(device=args.device, repeat=args.repeat, cases=results), allow_nan=False))


if __name__ == "__main__":
    main()
