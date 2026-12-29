"""Synthetic CPU pairs. Run python -m research.sparse_solvers.reuse_benchmark --repeat 3."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

if __name__ == "__main__":
    # Set these before importing BLAS. Importing this benchmark leaves the caller unchanged.
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import scipy
from scipy import sparse
from scipy.fft import dct, idct
from scipy.linalg import norm
from scipy.sparse.linalg import splu

from nhp.fem import ShiftedKrylov, solve_layers


def _section(side):
    line = sparse.diags([-1, 2.75, -1], [-1, 0, 1], shape=(side, side))
    return sparse.kronsum(line, line, format="csr")


def _dct(a, d, b):
    """Replay 04d4f8f with the same validation, CSR preparation and LU lifetime."""
    d, b = np.asarray(d), np.asarray(b)
    if not sparse.issparse(a) or a.ndim != 2 or np.iscomplexobj(a):
        raise ValueError("Expected a real sparse cross-section")
    n = a.shape[0]
    if (
        not n
        or a.shape != (n, n)
        or d.shape != (n,)
        or b.ndim != 2
        or not len(b)
        or b.shape[1] != n
    ):
        raise ValueError("Expected a square section, one coupling per dof and a load per layer")
    if any(v.dtype.kind not in "fiu" or not np.isfinite(v).all() for v in (d, b)) or np.any(d < 0):
        raise ValueError("Expected finite real loads and nonnegative coupling")
    a = sparse.csr_matrix(a, dtype=float, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    if not np.isfinite(a.data).all() or np.any(a.diagonal() <= 0) or (a - a.T).nnz:
        raise ValueError("Expected a finite symmetric positive definite cross-section")

    rhs = dct(b.astype(float, copy=False), axis=0, norm="ortho")
    eigenvalues = 4 * np.sin(np.arange(len(b)) * np.pi / (2 * len(b))) ** 2
    diagonal = sparse.diags(d, format="csr")
    for j, lam in enumerate(eigenvalues):
        lu = splu((a + lam * diagonal).tocsc(), permc_spec="MMD_AT_PLUS_A")
        rhs[j] = lu.solve(rhs[j])
        del lu
    return idct(rhs, axis=0, norm="ortho", overwrite_x=True)


def _paired(name, repeat, baseline, reuse, check, *, rtol, agreement, **settings):
    """Keep failed rounds visible. Publish medians only for fully verified pairs."""
    methods = {"baseline": baseline, "reuse": reuse}
    trials, errors = [], Counter()
    for trial in range(repeat + 1):
        order = list(reversed(methods)) if trial % 2 else list(methods)
        row = dict(warmup=trial == 0, order=order)
        results, fields = {}, {}
        for key in order:
            item = row[key] = {}
            try:
                start = perf_counter()
                results[key] = methods[key]()
                item["ms"] = 1000 * (perf_counter() - start)
                if not 0 < item["ms"] < np.inf:
                    del item["ms"]
                    raise ArithmeticError("Invalid elapsed time")
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                results.pop(key, None)
                errors[key + ".exception"] += 1
                item["exception"] = f"{type(exc).__name__}: {exc}"

        # Defer both independent checks so neither warms the cache for the second solve.
        for key in results:
            item = row[key]
            try:
                x, residuals, details = check(results[key])
                if not np.isfinite(residuals).all():
                    raise ArithmeticError("Nonfinite residual")
                item.update(details, max_relative_residual=float(max(residuals)))
                bad = np.flatnonzero(np.asarray(residuals) > rtol).tolist()
                if bad:
                    errors[key + ".residual"] += 1
                    item["failed_indices"] = bad
                if item.get("unconverged"):
                    errors[key + ".convergence"] += 1
                if not bad and not item.get("unconverged"):
                    fields[key] = x
                del x
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                errors[key + ".exception"] += 1
                item["exception"] = f"{type(exc).__name__}: {exc}"
        if len(fields) == 2:
            # The generated loads and reference fields are all nonzero.
            pairs = zip(fields["baseline"], fields["reuse"], strict=True)
            delta = max(norm(x - y) / norm(x) for x, y in pairs)
            row["max_relative_difference"] = float(delta) if np.isfinite(delta) else None
            if not delta <= agreement:
                errors["agreement"] += 1
        trials.append(row)
    times = speedup = paired = None
    if not errors:
        times = {key: median(t[key]["ms"] for t in trials[1:]) for key in methods}
        speedup = times["baseline"] / times["reuse"]
        ratios = [t["baseline"]["ms"] / t["reuse"]["ms"] for t in trials[1:]]
        paired = dict(median=median(ratios), minimum=min(ratios), maximum=max(ratios))
    return dict(
        name=name,
        **settings,
        rtol=rtol,
        agreement=agreement,
        trials=trials,
        errors=dict(errors),
        passed=not errors,
        median_ms=times,
        speedup=speedup,
        paired_speedup=paired,
    )


def _layers(name, repeat, a, d, b):
    def check(x):
        # Restore both end conditions and each internal flux without a modal transform.
        residual = (a @ x.T).T - b
        flux = d * np.diff(x, axis=0)
        residual[:-1] -= flux
        residual[1:] += flux
        return x, [norm(r) / norm(f) for r, f in zip(residual, b, strict=True)], {}

    return _paired(
        name,
        repeat,
        lambda: _dct(a, d, b),
        lambda: solve_layers(a, d, b),
        check,
        rtol=1e-12,
        agreement=1e-12,
        n=b.size,
        section=a.shape[0],
        section_nnz=int(a.nnz),
        layers=len(b),
        seed=448,
        timing="DCT vs solve_layers including input validation and factors, excluding replay",
        validation="Worst layer relative flux-balance residual and worst layer field difference",
    )


def _shifted(repeat, side, count):
    rng = np.random.default_rng(941)
    n = side**2
    k = _section(side)
    m = sparse.diags(rng.uniform(0.8, 1.2, n), format="csr")
    b = rng.normal(size=n) + 1j * rng.normal(size=n)
    shifts = np.linspace(0.5, 1.3, count) - 0.05j
    rtol, block, width = 1e-9, 8, 32
    start = perf_counter()
    factor = splu((k - shifts[0] * m).tocsc(), permc_spec="MMD_AT_PLUS_A")
    anchor_ms = 1000 * (perf_counter() - start)

    def run(batch):
        basis = ShiftedKrylov(k, m, b, shifts[0], factor.solve, max_basis=width)
        if batch:
            return list(basis.solve_many(shifts, rtol=rtol, block=block))
        return [basis.solve(s, rtol=rtol) for s in shifts]

    def check(results):
        rhs = norm(b)
        residuals = [
            norm(b - (k @ r.x - s * (m @ r.x))) / rhs for s, r in zip(shifts, results, strict=True)
        ]
        details = dict(
            dimension=max(r.dimension for r in results),
            unconverged=[i for i, r in enumerate(results) if not r.converged],
        )
        return [r.x for r in results], residuals, details

    return _paired(
        "shifted",
        repeat,
        lambda: run(False),
        lambda: run(True),
        check,
        rtol=rtol,
        agreement=1e-8,
        n=n,
        nnz=int(k.nnz),
        shifts=count,
        block=block,
        max_basis=width,
        seed=941,
        anchor_ms=anchor_ms,
        timing=(
            "solve vs solve_many, fresh bases including internal checks, "
            "excluding shared anchor and replay"
        ),
        validation="Worst shift relative residual of (K - shift M)x = b and worst field difference",
    )


def benchmark(repeat=3, *, layer_side=96, layers=24, shift_side=144, shifts=96):
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Expected a positive repeat count")
    if any(type(i) is not int or i < 2 for i in (layer_side, layers, shift_side, shifts)):
        raise ValueError("Use at least two grid cells, layers and shifts")
    rng = np.random.default_rng(448)
    a = _section(layer_side)
    b = rng.normal(size=(layers, a.shape[0]))
    d = rng.uniform(0.05, 0.4, a.shape[0])
    cases = [
        _layers("independent", repeat, a, np.zeros_like(d), b),
        _layers("uniform", repeat, a, d, np.broadcast_to(b[0], b.shape)),
        _layers("general", repeat, a, d, b),
        _shifted(repeat, shift_side, shifts),
    ]
    return dict(
        repeat=repeat,
        passed=all(c["passed"] for c in cases),
        cases=cases,
        numpy=np.__version__,
        scipy=scipy.__version__,
        threads={
            key: os.getenv(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeat", type=int, default=3, help="Use an even count to balance measured order"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Require a positive repeat count")
    report = benchmark(args.repeat)
    print(json.dumps(report, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
