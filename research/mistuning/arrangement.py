"""叶片排列与幅值上尾 / Fixed multiset of blade stiffnesses on the heated TD-45 model."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nhp.fem.band import CondensedBand
from nhp.fem.mistuning import sweep
from research.mistuning import reduction, rotating

BAND = (503.76, 553.76)
EO, LOSS = rotating.EO, rotating.LOSS


def screening_grid(hz):
    """Decode a reduced-precision copy of the prescribed uniform TD45 sweep.

    Only an exact, one-to-one match to the entire rounded design is a grid
    encoding. Preserve arbitrary interior probes at the given frequencies.
    """
    values = np.asarray(hz)
    if values.ndim != 1 or not values.size or values.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty real frequency grid")
    if values.dtype.kind == "f" and values.dtype.itemsize < 8 and values.size >= 2:
        nominal = np.linspace(*BAND, values.size)
        if np.array_equal(values, nominal.astype(values.dtype)):
            if np.any(values[1:] <= values[:-1]):
                raise ValueError("Stored frequencies coincide. Supply a higher precision grid")
            return nominal
    return values.astype(float, copy=False)


def layouts(delta, count, seed):
    """Listed layout, mirror, sorted, interleaved high-low, then iid random permutations."""
    if count < 0:
        raise ValueError("Expected a nonnegative sample count")
    d = np.sort(delta)
    mixed = d.copy()
    half = (len(d) + 1) // 2
    mixed[::2], mixed[1::2] = d[:half], d[half:][::-1]
    rng = np.random.default_rng(seed)
    fixed = np.stack([delta, delta[::-1], d, mixed])
    return np.vstack([fixed, *(rng.permutation(delta) for _ in range(count))])


def condensed(system, feedback, keep, hz, *, degree=6, recover=False):
    k, f, c = system
    dynamic = (1 + 1j * LOSS) * k + feedback
    band = CondensedBand(dynamic, f, c, keep, BAND, degree=degree)
    return band.solve(hz, recover=recover)


def compare(system, feedback, keep, hz, repeats=3):
    """Include all factorizations and test the complete pencil, with one warm-up."""
    hz = screening_grid(hz)
    timings = {mode: [] for mode in ("direct", "poles", "condensed")}
    for j in range(repeats + 1):
        result = {}
        for mode in list(timings)[:: 1 if j % 2 == 0 else -1]:
            start = perf_counter()
            if mode == "condensed":
                y = condensed(system, feedback, keep, hz).response
            else:
                y = sweep(*system, hz, LOSS, feedback=feedback, direct=mode == "direct")
            elapsed = perf_counter() - start
            if j:
                timings[mode].append(elapsed)
            result[mode] = y
        ref = result["direct"]
        for mode, y in result.items():
            err = np.linalg.norm(y - ref) / np.linalg.norm(ref)
            print(j, mode, "relative complex difference", err)
            if not err < 1e-7:
                raise ArithmeticError("Inconsistent response")
    k, f, _ = system
    x = condensed(system, feedback, keep, hz, recover=True).state.T
    residual = ((1 + 1j * LOSS) * k + feedback) @ x - x * (2 * np.pi * hz) ** 2 - f[:, None]
    err = np.max(np.linalg.norm(residual, axis=0)) / np.linalg.norm(f)
    print("Full reduced pencil residual", err)
    if not err < 1e-8:
        raise ArithmeticError("Excessive residual in reconstructed response")
    for mode, t in timings.items():
        print(mode, "[min, median, max] s", np.percentile(t, [0, 50, 100]))


def screen(basis, feedback, patterns, hz, *, degree=6):
    """Keep the largest and runner-up *blade* maxima, not two adjacent samples."""
    hz = screening_grid(hz)
    n, k = basis.lam.shape
    keep = np.arange(0, n * k, k)
    start = perf_counter()
    values = []
    for i, delta in enumerate(patterns):
        solution = condensed(basis.system(delta, EO), feedback, keep, hz, degree=degree)
        amp = abs(solution.response)
        best, runner = np.argsort(amp.max(0))[-2:][::-1]
        j = amp[:, best].argmax()
        values.append(
            [hz[j], best + 1, amp[j, best], amp[:, runner].max(), solution.residual.max()]
        )
        if i in (0, 1, 2, 3) or (i + 1) % 500 == 0:
            print(
                "layout",
                i,
                "seconds",
                perf_counter() - start,
                "Hz, blade, m, next, residual",
                np.array(values[-1]),
                flush=True,
            )
    return dict(
        zip(("frequency", "blade", "peak", "second", "residual"), np.array(values).T, strict=True)
    )


def run(solver, count, seed, *, timing=False, solid_tie=False, mapped=False):
    start = perf_counter()
    part, delta, feedback = rotating.prepare(solver, solid_tie=solid_tie, mapped=mapped)
    basis, free = reduction.reduce(part, len(delta), solver=solver, steps=4)
    matrix = feedback.project(part, free)
    print("Preparation [s]", perf_counter() - start, flush=True)
    hz = np.linspace(*BAND, 251)
    if timing:
        compare(
            basis.system(delta, EO), matrix, np.arange(0, basis.lam.size, basis.lam.shape[1]), hz
        )
    patterns = layouts(delta, count, seed)
    start = perf_counter()
    results = screen(basis, matrix, patterns, hz)
    print("Screen [s]", perf_counter() - start)
    if count:
        print(
            "Random layouts [µm] min, 5%, median, 95%, 99%, max",
            1e6 * np.percentile(results["peak"][4:], [0, 5, 50, 95, 99, 100]),
        )
    return dict(patterns=patterns, hz=hz, seed=seed, solid_tie=solid_tie, mapped=mapped, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--seed", type=int, default=67045)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--timing", action="store_true")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--solid-tie", action="store_true", help="Use the revised TD45 model")
    model.add_argument("--mapped", action="store_true", help="Use the TD45 centroid load model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    data = run(
        args.solver,
        args.count,
        args.seed,
        timing=args.timing,
        solid_tie=args.solid_tie,
        mapped=args.mapped,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            np.savez(file, **data)
