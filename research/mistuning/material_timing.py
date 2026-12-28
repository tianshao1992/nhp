"""Rotor 67 分项计时 / Alternate equal-work pairs and verify the outputs on every run."""

from time import perf_counter

import numpy as np

from research.mistuning import material_projection, material_tangent, rotor_material
from research.mistuning.rotating import EO


def compare(methods, *, repeats=3, tol=1e-8):
    """Two implementations, one warm-up, alternating order, errors outside timing."""
    times = {label: [] for label in methods}
    reference, candidate = methods
    worst = 0.0
    for rep in range(repeats + 1):
        output = {}
        for name in list(methods)[:: 1 if rep % 2 == 0 else -1]:
            start = perf_counter()
            output[name] = methods[name]()
            elapsed = perf_counter() - start
            if rep:
                times[name].append(elapsed)
        error = np.linalg.norm(output[candidate] - output[reference]) / np.linalg.norm(
            output[reference]
        )
        if not error <= tol:
            raise ArithmeticError(f"{candidate} differs from {reference}: {error}")
        worst = max(worst, error)
    for label, t in times.items():
        print(label, "seconds min / median / max", np.percentile(t, [0, 50, 100]), flush=True)
    print("Largest relative difference", worst, flush=True)
    return output[candidate]


def patterns(sensor, delta, count):
    """One static output per blade. Excludes permutation and dense map setup."""
    indices = np.arange(len(delta))
    matrix = sensor[(indices[None, :] - indices[:, None]) % len(delta)]
    order = np.random.default_rng(45).random((count, len(delta))).argsort(axis=1)
    cases = delta[order]
    print("Static tip shifts", count, flush=True)
    compare(
        {
            "Dense": lambda: cases @ matrix,
            "FFT": lambda: material_tangent.apply_pattern(sensor[None], cases)[:, 0],
        },
        repeats=5,
        tol=1e-12,
    )


def inverse(part, count, solve):
    """Real part of one EO2 load. Both paths reuse the already condensed interface."""
    phase = np.exp(-2j * np.pi * EO * np.arange(count) / count)
    rhs = part.assemble(part.force[:, None] * phase).real
    probe = compare(
        {
            "Backsolve": lambda: solve(rhs, reuse=False),
            "Stored modes": lambda: solve(rhs, reuse=True),
        },
        tol=1e-7,
    )
    diff = part.assemble(part.k @ part.expand(probe)) - rhs
    if not np.linalg.norm(diff) < 1e-7 * np.linalg.norm(rhs):
        raise ArithmeticError("Unresolved real reference solve")


def projection(sector, free, change):
    """Time one local projection, including basis preparation and phase restoration."""
    if not material_projection._paired(sector, free):
        raise ValueError("Expected conjugate pairs for this benchmark")

    def project(standing):
        w, p = material_projection._basis(sector, free, standing)
        reduced = w.conj().T @ (change @ w)
        return p.conj().T @ reduced @ p if standing else reduced

    compare({"Complex": lambda: project(False), "Standing": lambda: project(True)}, tol=1e-9)


def derivative(sector, groups, u0, count, solver, solve):
    """Charge the wave factors to the standalone path. State the interface setup separately."""

    def run(inverse):
        q, _ = rotor_material.impulse_response(sector, groups, u0, count, solver, inverse=inverse)
        return q

    compare({"Separate waves": lambda: run(None), "Reuse interface": lambda: run(solve)}, tol=1e-6)
