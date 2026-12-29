"""失谐排列批处理 / Same blade multiset, coupled wave matrices and frequency grid."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nhp.fem.batch_band import batch_band, grid_peaks
from research.mistuning import arrangement, full, reduction, rotating


class LayoutBatch:
    """Keep the lowest mode of every wave first. Work with constant feedback."""

    def __init__(self, basis, feedback, hz, *, xp=np):
        self.xp = xp
        n, k = basis.lam.shape
        if k < 2 or np.shape(feedback) != (n * k, n * k):
            raise ValueError("Need at least two modes per wave and matching feedback")
        # Validate the host and device paths against the same physical endpoints.
        if hasattr(hz, "__cuda_array_interface__"):
            import cupy as cp

            hz = cp.asnumpy(hz)
        hz = arrangement.screening_grid(hz)
        if hz.min() != arrangement.BAND[0] or hz.max() != arrangement.BAND[1]:
            raise ValueError("Use the full TD45 screening band")
        self.n, self.hz = n, xp.asarray(hz)
        low = np.arange(0, n * k, k)
        ids = np.r_[low, np.setdiff1d(np.arange(n * k), low)]
        self.ids = ids
        _, drive, output = basis.system(np.zeros(n), arrangement.EO)
        self.f = xp.asarray(drive[ids])
        self.c = xp.asarray(output[:, ids])
        ix = np.ix_(ids, ids)
        scale = 1 + 1j * arrangement.LOSS
        self.base = xp.asarray(feedback[ix] + np.diag(scale * basis.lam.flat[ids]))
        self.blade = xp.asarray(scale * basis.blade[ix])
        self.index = xp.asarray((ids[None, :] // k - ids[:, None] // k) % n, dtype=xp.int32)

    def matrices(self, patterns):
        """Each sample changes only the Fourier coefficients of the scatter."""
        xp = self.xp
        p = xp.asarray(patterns)
        if (
            p.ndim != 2
            or p.shape[1] != self.n
            or p.dtype.kind not in "iuf"
            or not bool((p > -1).all())
        ):
            raise ValueError("Expected one real relative scatter > -1 per blade")
        c = xp.fft.fft(p.astype(float), norm="forward")
        return self.base + self.blade * c[:, self.index]

    def solve(self, patterns, *, mixed=False, recover=False):
        return batch_band(
            self.matrices(patterns), self.f, self.c, self.n, self.hz, mixed=mixed, recover=recover
        )


def screen(model, patterns, *, chunk=64, mixed=False, interpolate=False):
    """Return the same grid maxima as arrangement.screen without copying time histories."""
    if type(chunk) is not int or chunk < 1 or not len(patterns):
        raise ValueError("Need a positive batch size and at least one layout")
    xp = model.xp
    results = []
    for i in range(0, len(patterns), chunk):
        solution = model.solve(patterns[i : i + chunk], mixed=mixed)
        amp = abs(solution.response)
        best = amp.max(axis=1)
        j = best.argmax(axis=1)
        row = xp.arange(len(j))
        k = amp[row, :, j].argmax(axis=1)
        peaks = best[row, j]
        best[row, j] = -xp.inf
        result = xp.stack(
            (model.hz[k], j + 1, peaks, best.max(axis=1), solution.residual.max(axis=1)), axis=1
        )
        if interpolate:
            hz, maxima = grid_peaks(model.hz, amp)
            lead = maxima.argmax(axis=1)
            refined = maxima[row, lead]
            maxima[row, lead] = -xp.inf
            estimate = xp.stack((hz[row, lead], lead + 1, refined, maxima.max(axis=1)), axis=1)
            result = xp.concatenate((result, estimate), axis=1)
        results.append(result if xp is np else xp.asnumpy(result))
    keys = ("frequency", "blade", "peak", "second", "residual")
    if interpolate:
        keys += ("estimated_hz", "estimated_blade", "estimated_peak", "estimated_second")
    return dict(zip(keys, np.vstack(results).T, strict=True))


def compare_screen(ref, row):
    """Require the same leader away from ties. Amplitudes must agree everywhere."""
    for name in ("peak", "second"):
        np.testing.assert_allclose(ref[name], row[name], rtol=1e-8, atol=1e-15)
    tie = np.isclose(ref["peak"], ref["second"], rtol=1e-8, atol=1e-15)
    for name in ("frequency", "blade"):
        np.testing.assert_array_equal(ref[name][~tie], row[name][~tie])
    return int(tie.sum())


def shortlist(rows, count=2):
    """Original, both random tails and closest two-blade races. Exclude other controls."""
    values = np.asarray(rows["peak"])[4:]
    gap = values - np.asarray(rows["second"])[4:]
    if (
        type(count) is not int
        or not 1 <= count <= len(values)
        or values.ndim != 1
        or not np.isfinite(values).all()
        or not np.all((gap >= 0) & (gap <= values))
    ):
        raise ValueError("Need finite, ordered random blade maxima and a valid sample count")
    order = np.argsort(values)
    ids = np.r_[order[:count], order[-count:], np.argsort(gap)[:count]]
    return np.unique(np.r_[0, 4 + ids])


def verify_candidates(part, basis, free, feedback, patterns, rows, solver, indices):
    """Separate grid error and projection error at the reduced peak, not a full FE peak search."""
    from research.mistuning.material_layout import peak

    gas = feedback.project(part, free)
    with full.static_inverse(part, len(patterns[0]), solver) as solve:
        for i in indices:
            d = patterns[i]
            candidate, j = peak(basis, gas, d)
            ref = arrangement.sweep(
                *basis.system(d, arrangement.EO),
                [candidate.hz],
                arrangement.LOSS,
                feedback=gas,
                direct=True,
            )[0]
            result = full.balance(
                part,
                basis,
                free,
                solve,
                d,
                arrangement.EO,
                candidate.hz,
                arrangement.LOSS,
                modes=4,
                feedback=feedback,
            )
            if not result.converged:
                raise ArithmeticError(f"Full check failed for layout {i}: {result.residuals}")
            amplitude = abs(result.tips)
            error = np.linalg.norm(result.tips - ref) / np.linalg.norm(result.tips)
            print(
                "index, grid / refined / FE [µm], blades, Hz, residual, relative complex error",
                i,
                rows["peak"][i] * 1e6,
                candidate.amplitude * 1e6,
                amplitude.max() * 1e6,
                int(rows["blade"][i]),
                j + 1,
                amplitude.argmax() + 1,
                candidate.hz,
                result.residuals[-1],
                error,
                flush=True,
            )


def audit(model, basis, feedback, patterns, *, mixed=False):
    """Direct check of every reconstructed state on a small batch. CPU double precision."""
    data = model.solve(patterns, mixed=mixed, recover=True)

    def host(x):
        return x if model.xp is np else model.xp.asnumpy(x)

    hz = host(model.hz)
    shift = (2 * np.pi * hz) ** 2
    order = np.argsort(model.ids)
    largest = np.zeros(4)
    for pattern, x, y in zip(patterns, host(data.state), host(data.response), strict=True):
        system = basis.system(pattern, arrangement.EO)
        ref = arrangement.condensed(system, feedback, model.ids[: model.n], hz)
        k, f, c = system
        u = x[:, order].T
        dynamic = (1 + 1j * arrangement.LOSS) * k + feedback
        defect = dynamic @ u - u * shift - f[:, None]
        probes = np.unique([0, len(hz) - 1, abs(y).max(axis=1).argmax()])
        direct = np.stack(
            [c @ np.linalg.solve(dynamic - shift[i] * np.eye(len(f)), f) for i in probes]
        )
        norm = np.linalg.norm(ref.response)
        errors = (
            np.max(np.linalg.norm(defect, axis=0)) / np.linalg.norm(f),
            np.linalg.norm((c @ u).T - y) / norm,
            np.linalg.norm(ref.response - y) / norm,
            np.linalg.norm(y[probes] - direct) / np.linalg.norm(direct),
        )
        largest = np.maximum(largest, errors)
    if not np.all(largest < 1e-8):
        raise ArithmeticError(f"State balance or complex response check failed: {largest}")
    return largest


def benchmark(basis, feedback, patterns, *, chunk=64, repeats=3):
    """Compare a single CPU process and two device methods on identical inputs."""
    import cupy as cp

    if repeats < 1:
        raise ValueError("Set at least one timing repetition")
    hz = np.linspace(*arrangement.BAND, 251)
    gpu = LayoutBatch(basis, feedback, hz, xp=cp)
    for mixed in [False, True]:
        print(
            "Reconstructed equilibrium, readout, sweep, direct probes",
            mixed,
            audit(gpu, basis, feedback, patterns[: min(8, chunk)], mixed=mixed),
            flush=True,
        )
    timers = {"CPU": [], "GPU": [], "mixed": []}
    for run in range(repeats + 1):
        results = {}
        for key in list(timers)[:: (-1 if run % 2 else 1)]:
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            if key == "CPU":
                results[key] = arrangement.screen(basis, feedback, patterns, hz)
            else:
                results[key] = screen(gpu, patterns, chunk=chunk, mixed=key == "mixed")
            cp.cuda.get_current_stream().synchronize()
            if run:
                timers[key].append(perf_counter() - start)
        ref = results["CPU"]
        for method, row in results.items():
            tied = compare_screen(ref, row)
            print(
                run,
                method,
                "ties",
                tied,
                "max peak difference [µm], worst estimate",
                1e6 * max(abs(row["peak"] - ref["peak"])),
                max(row["residual"]),
                flush=True,
            )
    for key, t in timers.items():
        print(key, len(patterns), "seconds [min, median, max]", np.percentile(t, [0, 50, 100]))
    print("CuPy memory pool [MiB]", cp.get_default_memory_pool().total_bytes() / 2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--count", type=int, default=252)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--seed", type=int, default=67045)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--interpolate", action="store_true", help="Also estimate off-grid peaks")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--model", choices=("mapped", "heated", "solid"), default="mapped")
    parser.add_argument(
        "--verify", action="store_true", help="Recheck random tails and close races in full FE"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    if args.verify and args.count < 2:
        parser.error("--verify needs at least two random permutations")
    import cupy as cp

    start = perf_counter()
    options = dict(mapped=args.model == "mapped", solid_tie=args.model == "solid")
    part, delta, feedback = rotating.prepare(args.solver, **options)
    basis, free = reduction.reduce(part, len(delta), solver=args.solver, steps=4)
    matrix = feedback.project(part, free)
    patterns = arrangement.layouts(delta, args.count, args.seed)
    hz = np.linspace(*arrangement.BAND, 251)
    model = LayoutBatch(basis, matrix, hz, xp=cp)
    print("Preparation [s]", perf_counter() - start, flush=True)
    if args.timing:
        benchmark(basis, matrix, patterns, chunk=args.chunk)
    print(
        "Audit",
        audit(model, basis, matrix, patterns[: min(args.chunk, 8)], mixed=args.mixed),
        flush=True,
    )
    start = perf_counter()
    rows = screen(model, patterns, chunk=args.chunk, mixed=args.mixed, interpolate=args.interpolate)
    print("Screen [s]", perf_counter() - start, "max estimated residual", rows["residual"].max())
    if args.count:
        print(
            "Min, 5%, median, 95%, 99%, max [µm]",
            1e6 * np.percentile(rows["peak"][4:], [0, 5, 50, 95, 99, 100]),
        )
        if args.interpolate:
            changed = rows["blade"][4:] != rows["estimated_blade"][4:]
            print("Changed estimated leaders in random layouts", int(changed.sum()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            np.savez(
                file,
                patterns=patterns,
                hz=hz,
                seed=args.seed,
                mixed=args.mixed,
                **options,
                **rows,
            )
    if args.verify:
        indices = shortlist(rows)
        print(
            "Tail audit", indices, audit(model, basis, matrix, patterns[indices], mixed=args.mixed)
        )
        verify_candidates(part, basis, free, feedback, patterns, rows, args.solver, indices)


if __name__ == "__main__":
    main()
