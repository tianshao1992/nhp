"""Coupled EO4 shroud contact. Compare complete Newton calls and axial adjoints.

Use the cached NDCSI4 H8 mesh. Reuse the same exact FE receptances, but start
each solve at the all-stick prediction. Explicitly verify every orbit, including
the warm-up, with net-load sparse FE solves outside the timers. No reseeding.
"""

import argparse
import json
from importlib import import_module
from math import tau
from statistics import median
from time import perf_counter

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs
from papers.shroud import Case, field_adjoint, recover, sectors, surface

from .warp_modes import _decisions, _models

gradient = import_module("papers.2006_direct_resonance.distributed").gradient

# Hz, harmonics, bins per axis (0 = nodes), grid axis, preload N, samples.
CASES = (
    (2810, 1, 2, None, 3.0, 64),
    (2800, 3, 0, 2, 3.0, 128),
    (2800, 3, 0, 2, 3.0, 256),
    (2800, 5, 0, 2, 3.0, 128),
    (2800, 3, 0, 2, 0.105, 128),
)


def _certify(frames, hz, case, reference, adj):
    """Independent residual and transpose product at this solver's own displacement."""
    orbit = case.orbit
    q = pairs(orbit.displacement.reshape(reference.free.shape))
    lin = reference.linearize(q)
    rhs = gradient(case)
    defect = np.linalg.norm(lin.jacobian.T @ adj.ravel() - rhs.ravel()) / np.linalg.norm(rhs)
    residual = np.max(abs(lin.residual))
    if not (residual < 2e-9 and defect < 1e-8):
        raise ArithmeticError(f"Unverified port balance or adjoint: {residual=}, {defect=}")
    [(checked, row)] = recover(frames, hz, [case])
    metrics = checked.metrics()
    if not metrics["violation_N"] <= 1e-9:
        raise ArithmeticError("Unresolved stick state")
    return dict(
        residual_um=float(residual),
        adjoint_relative=float(defect),
        axial_um=float(metrics["axial_um"]),
        open_points=int(metrics["open_points"]),
        slip_points=int(metrics["slip_points"]),
        work_uJ=float(metrics["work_uJ"]),
        history_N=float(metrics["history_N"]),
        iterations=int(orbit.iterations),
        field_bound_N=float(row["field_bound_N"]),
        jump_um=float(row["jump_um"]),
        balance_uJ=float(row["balance_uJ"]),
        slopes={k: -float(np.vdot(adj, v)) for k, v in lin.partials.items()},
    )


def _compare(a, b):
    """Preserve the branch and the per-patch history, including phase."""
    for key in ("displacement", "reaction", "work", "opened"):
        np.testing.assert_allclose(
            getattr(a, key), getattr(b, key), atol=1e-8, rtol=1e-8, equal_nan=False
        )
    np.testing.assert_array_equal(a.slipped, b.slipped)
    return float(np.max(abs(a.displacement - b.displacement)))


def benchmark(geometry, settings, device, repeat, *, compare=False):
    import warp as wp

    if repeat < 1:
        raise ValueError("Require a positive repeat count")
    frames, area, x = geometry
    hz, harmonics, bins, axis, preload, samples = settings
    face = surface(x, area, bins)
    grid = PhaseGrid(axis)
    law = Law(0.22, 0.10, preload, 0.30, samples)
    responses = [frames[h % 2].direct(tau * h * hz) for h in range(harmonics + 1)]
    g, free = face.project(responses)
    data = g, free, face.area, law
    cpu = JenkinsBalance(*data, grid=grid)
    models = _models(cpu, device, compare)
    trials = []
    for i in range(repeat + 1):
        row, cases = {}, {}
        for key in reversed(models) if i % 2 else models:
            if not key.startswith("cpu"):
                wp.synchronize_device(device)
            start = perf_counter()
            orbit = models[key].newton()
            if not key.startswith("cpu"):
                wp.synchronize_device(device)
            ms = (perf_counter() - start) * 1000
            case = cases[key] = Case(face, law, orbit, grid)
            q = pairs(orbit.displacement.reshape(free.shape))
            rhs = gradient(case)
            start = perf_counter()
            lin = models[key].linearize(q)
            adj = lin.solve(rhs, transpose=True)
            if not key.startswith("cpu"):
                wp.synchronize_device(device)
            elapsed = (perf_counter() - start) * 1000
            row[key] = dict(
                newton_ms=ms,
                adjoint_ms=elapsed,
                **_certify(frames, hz, case, cpu, adj),
            )
        row["max_displacement_diff_um"] = max(
            _compare(cases["cpu"].orbit, cases[k].orbit) for k in cases if k != "cpu"
        )
        for name, slope in row["cpu"]["slopes"].items():
            for k in cases:
                np.testing.assert_allclose(row[k]["slopes"][name], slope, atol=1e-7, rtol=1e-7)
        if i:
            trials.append(row)
        else:
            warmup = row

    # Apply the full FE transpose to the last Warp orbit using the CPU tangent.
    target = cases["warp"]
    q = pairs(target.orbit.displacement.reshape(free.shape))
    slopes, history = field_adjoint(frames, hz, target, cpu.linearize(q), gradient(target))
    for k in cases:
        for name, value in row[k]["slopes"].items():
            np.testing.assert_allclose(value, slopes[name], atol=1e-7, rtol=1e-7)
    return dict(
        hz=hz,
        harmonics=harmonics,
        points=len(face.area),
        axis=axis,
        preload_N=preload,
        samples=samples,
        initial="all-stick",
        trials=trials,
        median_ms={
            label: {key: median(t[key][label + "_ms"] for t in trials) for key in models}
            for label in ("newton", "adjoint")
        },
        field_slopes={k: float(v) for k, v in slopes.items()},
        field_adjoint_error=float(history[-1]),
        **(dict(warmup=warmup, **_decisions(models)) if compare else {}),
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
    geometry = sectors(1)
    results = []
    for settings in CASES:
        print("EO4", settings, flush=True)
        results.append(
            benchmark(geometry, settings, args.device, args.repeat, compare=args.compare)
        )
    print(json.dumps(dict(device=args.device, repeat=args.repeat, cases=results), allow_nan=False))


if __name__ == "__main__":
    main()
