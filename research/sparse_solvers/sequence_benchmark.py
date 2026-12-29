"""Compare rebuilding and reusing SPD analysis on four matrices. Uses cached inputs only."""

import argparse
import hashlib
import json
import os
from time import perf_counter

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import norm
from scipy.sparse.linalg import splu

from research.sparse_solvers import industrial_data as data
from research.sparse_solvers.reuse_benchmark import _paired

CASES = ("tridiagonal", "nasa4704", "rail79841")
BACKENDS = ("pardiso", "cudss")
ALPHA = (0.0, 1e-5, 1e-3, 1e-2)
TOL = 1e-9
SEED = 4704


def _inputs(case):
    if case == "nasa4704":
        p = data.suite(case)
        k, b = p["A"], p["b"]
    elif case == "rail79841":
        k, loads, _ = data.rail(79841)
        b = loads[:, 0]
    else:
        k = sparse.diags([-1.0, 2.5, -1.0], [-1, 0, 1], shape=(4096, 4096))
        b = np.zeros(4096)
        b[::71] = 1
    k = sparse.csr_matrix(k, dtype=float)
    k.sum_duplicates()
    k.sort_indices()
    n = k.shape[0]
    if k.shape != (n, n) or np.any(k.diagonal() <= 0) or (k - k.T).nnz:
        raise ValueError("Expected symmetric matrix with positive diagonal")
    matrices = [k]
    for alpha in ALPHA[1:]:
        updated = k.copy()
        updated.setdiag((1 + alpha) * k.diagonal())
        updated.sort_indices()
        if not (
            np.array_equal(updated.indptr, k.indptr) and np.array_equal(updated.indices, k.indices)
        ):
            raise ValueError("The CSR pattern changed")
        matrices.append(updated)

    rng = np.random.default_rng(SEED)
    spot = np.zeros(n)
    spot_indices = rng.choice(n, 32, replace=False)
    spot[spot_indices] = rng.normal(size=32)
    exact = rng.normal(size=n)
    graded = rng.normal(size=(2, n))
    graded[1] *= np.geomspace(1e-8, 1.0, n)
    b = np.asarray(b, dtype=float).ravel()
    loads = [b, np.ones(n), spot, *graded, b * 1e-9, b * 1e9, k @ exact]
    return matrices, np.asfortranarray(np.column_stack(loads)), exact


def _sequence(backend, matrix, width):
    from nhp import fem

    if backend == "cudss":
        return fem.cudss_sequence(matrix, width)
    return fem.pardiso_sequence(matrix, threads=1)


def _relative(x, y):
    return [float(norm(a - b) / norm(b)) for a, b in zip(x.T, y.T, strict=True)]


def _pattern(a):
    """Fingerprint the ordered CSR coordinates independently of index width."""
    h = hashlib.sha256()
    for part in (a.shape, a.indptr, a.indices):
        h.update(np.asarray(part, dtype="<i8").tobytes())
    return h.hexdigest()


def benchmark(case="tridiagonal", backend="pardiso", repeat=4):
    if case not in CASES or backend not in BACKENDS or type(repeat) is not int or repeat < 1:
        raise ValueError("Expected a known case, backend and positive repeat count")
    matrices, rhs, exact = _inputs(case)
    n, width = rhs.shape
    rhs.setflags(write=False)
    # MMD_AT_PLUS_A is particularly costly on the Rail section. Only this
    # independent, untimed reference uses SuperLU. Report its cost separately.
    order = "COLAMD" if case == "rail79841" else "MMD_AT_PLUS_A"
    start = perf_counter()
    reference, fill = [], []
    for a in matrices:
        lu = splu(a.tocsc(), permc_spec=order, diag_pivot_thresh=0)
        fill.append(lu.nnz)
        reference.append(lu.solve(rhs))
        del lu
    reference_ms = (perf_counter() - start) * 1000
    ref_residuals = [_relative(a @ x, rhs) for a, x in zip(matrices, reference, strict=True)]
    if (
        not np.all(np.asarray(ref_residuals) <= TOL)
        or norm(reference[0][:, -1] - exact) / norm(exact) > TOL
    ):
        raise ArithmeticError("SuperLU reference failed verification")

    def run(groups):
        fields = []
        try:
            for first, *updates in groups:
                with _sequence(backend, first, width) as solve:
                    fields.append(solve(rhs))
                    for a in updates:
                        solve.refactor(a)
                        fields.append(solve(rhs))
        except (ImportError, OSError, AttributeError) as exc:
            raise RuntimeError(str(exc)) from exc
        return fields

    def check(fields):
        residuals, errors = [], []
        for a, x, ref in zip(matrices, fields, reference, strict=True):
            if x.shape != rhs.shape or not np.isfinite(x).all():
                raise ArithmeticError("Invalid solution")
            residuals.extend(_relative(a @ x, rhs))
            errors.extend(_relative(x, ref))
        manufactured = float(norm(fields[0][:, -1] - exact) / norm(exact))
        if not np.isfinite(errors + [manufactured]).all():
            raise ArithmeticError("Nonfinite solution error")
        bad = [i for i, e in enumerate(errors) if e > TOL]
        details = dict(
            relative_residuals=residuals,
            vs_superlu=errors,
            vs_exact_k0=manufactured,
            failed_superlu_indices=bad,
            unconverged=len(bad) + int(manufactured > TOL),
        )
        return [v for x in fields for v in x.T], residuals, details

    report = _paired(
        case,
        repeat,
        lambda: run([[a] for a in matrices]),
        lambda: run([matrices]),
        check,
        rtol=TOL,
        agreement=TOL,
        backend=backend,
        n=n,
        nnz=int(matrices[0].nnz),
        alpha=ALPHA,
        seed=SEED,
        numpy=np.__version__,
        scipy=scipy.__version__,
        rhs=["synthetic" if case == "tridiagonal" else "published_0"]
        + "uniform localized32 normal graded8 scaled_1e-9 scaled_1e9 manufactured_K0".split(),
        input_sha256=data.DIGEST.get("fenics_rail_79841" if case == "rail79841" else case),
        pattern_sha256=_pattern(matrices[0]),
        width=width,
        thread_env={
            key: os.getenv(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        rhs_sha256_f=hashlib.sha256(rhs.tobytes(order="F")).hexdigest(),
        reference_order=order,
        reference_lu_nnz=fill,
        reference_ms=reference_ms,
        reference_residuals=ref_residuals,
        timing="Host to host, including analysis, four factorizations, solves and release",
        validation="Matrix-major, then RHS column. All errors are relative 2-norms.",
    )
    return dict(repeat=repeat, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default=CASES[0])
    parser.add_argument("--backend", choices=BACKENDS, default=BACKENDS[0])
    parser.add_argument("--repeat", type=int, default=4)
    args = parser.parse_args()
    try:
        report = benchmark(**vars(args))
    except (ValueError, ArithmeticError, OSError, RuntimeError) as exc:
        report = dict(**vars(args), passed=False, error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(report, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
