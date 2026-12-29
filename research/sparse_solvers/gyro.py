"""Butterfly gyro / 复动刚度逐频分解与实静刚度预条件 GMRES。

https://sparse.tamu.edu/Oberwolfach (gyro/README.txt, gyro.C.names).
The ANSYS benchmark models structural forcing only. With exp(iωt),
[(1+iωβ) K - ω² M] x = B F, y = C x. C selects detector displacements.
"""

import argparse
from contextlib import ExitStack
from numbers import Integral
from time import perf_counter

import numpy as np
from numpy.linalg import norm
from scipy.sparse import linalg

from nhp.fem import ShiftedKrylov, pardiso_sequence
from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record
from research.sparse_solvers.solvers import backend

HZ = (1800, 2300, 2384, 2398.8, 2600)
FORCE_N = 0.055e-6
BETA_S = 1e-6
RESPONSE_RTOL = 1e-7
METHODS = ("SuperLU", "PARDISO-1", "PARDISO-8", "cuDSS")
SEQUENCE = ("Fresh-8", "Reuse-8", "Shifted-8")
STATIC = tuple(f"Static-{name}" for name in METHODS)
BATCH = tuple(f"Batch-{name}" for name in METHODS)
SHARED = STATIC + BATCH + ("Shifted-8",)


def _gmres(d, b, solve, rtol, maxiter):
    """K⁻¹(Re r + i Im r) uses two real RHS per application. CPU Krylov basis."""
    steps = 0

    def count(_):
        nonlocal steps
        steps += 1

    def inverse(r):
        x = solve(np.column_stack((r.real, r.imag)))
        return x[:, 0] + 1j * x[:, 1]

    pre = linalg.LinearOperator(d.shape, matvec=inverse, dtype=complex)
    # legacy counts inner iterations, not restart cycles. 每个频点零初值。
    x, info = linalg.gmres(
        d,
        b,
        M=pre,
        rtol=rtol,
        atol=0,
        restart=20,
        maxiter=maxiter,
        callback=count,
        callback_type="legacy",
    )
    return x, steps, info


def _outputs(aux, x, ref):
    """Use MAT channel names. 表 2 的 m/p 顺序与原文件 gyro.C.names 不同。"""
    y, y0 = aux["C"] @ x, aux["C"] @ ref
    if not (0 < norm(ref) < np.inf and 0 < norm(y0) < np.inf):
        raise ArithmeticError("Check nonzero gyro reference and detector responses")
    j = np.argmax(abs(y0))
    names = aux["cname"]
    fields = dict(
        forward=norm(x - ref) / norm(ref),
        output_error=norm(y - y0) / norm(y0),
        channel=names[j],
        amplitude=abs(y[j]),
        phase_deg=np.angle(y[j], deg=True),
        phase_error_deg=np.angle(y[j] * y0[j].conjugate(), deg=True),
    )
    for name, value in zip(names, y, strict=True):
        fields[f"{name}_amplitude"] = abs(value)
        fields[f"{name}_deg"] = np.angle(value, deg=True)
    return fields


def sweep(
    problem,
    methods=("SuperLU",),
    hz=HZ,
    *,
    trial=0,
    rtol=1e-8,
    maxiter=60,
    response_rtol=RESPONSE_RTOL,
    block=8,
    cuda_replay=False,
):
    """Sum total_ms by method and trial. 分解 K 计入首点，退出上下文计入末点。

    Direct solves factor each D. Shifted-8 factors only the first normalized D.
    Static-* uses one real factorization of K and a shared real Arnoldi basis.
    Batch-* also reprojects early fields in each block. Count shared work at
    the first field of that block. Compare sums over the entire sweep.
    cuda_replay applies only to shifted methods with a shared basis.
    Exclude assembly, loading and external verification. Include host/device transfers.
    Require a successful solver status, physical balance and agreement with the
    direct reference in both full-field and detector-vector relative 2-norm.
    """
    if not len(hz) or not methods or maxiter < 1 or not 0 < rtol < 1:
        raise ValueError("Choose frequencies, methods, positive steps and 0 < rtol < 1")
    if not 0 < response_rtol < 1:
        raise ValueError("Choose 0 < response_rtol < 1 for field and detector checks")
    if (
        not set(methods) <= set(METHODS + SEQUENCE + STATIC + BATCH)
        or not np.all(np.isfinite(hz))
        or min(hz) <= 0
    ):
        raise ValueError("Expected a supported backend and positive finite frequencies")
    if isinstance(block, bool) or not isinstance(block, Integral) or block < 1:
        raise ValueError("Expected a positive integer block size")
    if not isinstance(cuda_replay, bool) or (cuda_replay and not set(methods).intersection(SHARED)):
        raise ValueError("cuda_replay requires at least one shared-basis method")
    aux = problem["aux"]
    k, m = problem["A"].tocsr(), aux["M"].tocsr()
    k.sort_indices()
    b = FORCE_N * aux["B"].toarray().ravel()
    refs = {}

    def run(method, solve=None, factors=None):
        rows = []
        basis = None
        batch = method in BATCH
        for position, f in enumerate(hz):
            w = 2 * np.pi * f
            d = (1 + 1j * w * BETA_S) * k - w**2 * m
            start = perf_counter()
            if method in SHARED:
                # D = scale (K − σ M). Only the scalar shift and load amplitude vary.
                scale = 1 + 1j * w * BETA_S
                shift = w**2 / scale
                if basis is None:
                    if method == "Shifted-8":
                        anchor = factors.enter_context(pardiso_sequence(k - shift * m, threads=8))
                    else:
                        anchor = solve
                    basis = ShiftedKrylov(
                        k,
                        m,
                        b,
                        shift if method == "Shifted-8" else 0,
                        anchor,
                        max_basis=maxiter,
                        real_basis=method != "Shifted-8",
                        cuda_replay=cuda_replay,
                    )
                    if batch:
                        omega = 2 * np.pi * np.asarray(hz, dtype=float)
                        shifts = omega**2 / (1 + 1j * omega * BETA_S)
                        results = basis.solve_many(shifts, rtol=rtol, block=block, enrich=True)
                previous = basis.dimension
                checks, fallbacks = basis.cuda_checks, basis.cuda_fallbacks
                ready = perf_counter()
                result = next(results) if batch else basis.solve(shift, rtol=rtol)
                x = result.x / scale
                # Block reconstruction can use a checked short prefix even
                # though later frequencies have already extended this basis.
                steps, info = basis.dimension - previous, int(not result.converged)
                done = perf_counter()
            elif factors is not None:
                # 同一稀疏模式沿用排序，每频点都更新数值因子。
                try:
                    if solve is None or method == "Fresh-8":
                        solve = factors.enter_context(pardiso_sequence(d, threads=8))
                    else:
                        solve.refactor(d)
                    ready = perf_counter()
                    x, steps, info = solve(b), 0, 0
                    done = perf_counter()
                    if method == "Fresh-8":
                        factors.close()
                except Exception as error:
                    error.add_note(f"{method} at {f} Hz")
                    raise
            elif solve is None:
                lu = linalg.splu(d.tocsc(), permc_spec="MMD_AT_PLUS_A")
                ready = perf_counter()
                x, steps, info = lu.solve(b), 0, 0
                done = perf_counter()
                del lu
                refs[f] = x
            else:
                ready = start
                x, steps, info = _gmres(d, b, solve, rtol, maxiter)
                done = perf_counter()
            total = perf_counter() - start
            residual = norm(d @ x - b) / norm(b)
            if method == "Complex-SuperLU" and not residual <= 1e-7:
                raise ArithmeticError(f"Check gyro reference residual at {f} Hz")
            outputs = _outputs(aux, x, refs[f])
            balance_passed = bool(residual <= rtol)
            response_passed = bool(
                outputs["forward"] <= response_rtol and outputs["output_error"] <= response_rtol
            )
            rows.append(
                dict(
                    method=method,
                    trial=trial,
                    hz=f,
                    rtol=rtol,
                    response_rtol=response_rtol,
                    maxiter=maxiter,
                    steps=steps,
                    block=block if batch else None,
                    block_start=(position % block == 0) if batch else None,
                    field_dimension=result.dimension if basis is not None else None,
                    cuda_replay=cuda_replay and basis is not None,
                    cuda_checks=basis.cuda_checks - checks if basis is not None else 0,
                    cuda_fallbacks=basis.cuda_fallbacks - fallbacks if basis is not None else 0,
                    basis_size=basis.dimension if basis is not None else None,
                    basis_bytes=basis.u.nbytes + basis.v.nbytes if basis is not None else None,
                    shifted_residual=result.residual if basis is not None else None,
                    refinements=result.refinements if basis is not None else None,
                    info=info,
                    residual=residual,
                    balance_passed=balance_passed,
                    response_passed=response_passed,
                    passed=bool(info == 0 and balance_passed and response_passed),
                    setup_ms=(ready - start) * 1e3,
                    solve_ms=(done - ready) * 1e3,
                    total_ms=total * 1e3,
                    **outputs,
                )
            )
        return rows

    yield from run("Complex-SuperLU")
    j = trial % len(methods)
    for method in methods[j:] + methods[:j]:
        if method in SEQUENCE:
            with ExitStack() as factors:
                rows = run(method, factors=factors)
                end = perf_counter()
            if method != "Fresh-8":
                rows[-1]["total_ms"] += (perf_counter() - end) * 1e3
            yield from rows
            continue
        start = perf_counter()
        static = method in STATIC + BATCH
        engine = method.split("-", 1)[1] if static else method
        with backend(k, 1 if static else 2, engine) as (solve, _):
            setup = (perf_counter() - start) * 1e3
            rows = run(method if static else f"GMRES-{method}", solve)
            end = perf_counter()
            del solve
        rows[-1]["total_ms"] += (perf_counter() - end) * 1e3
        rows[0]["setup_ms"] += setup
        rows[0]["total_ms"] += setup
        yield from rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", choices=METHODS + SEQUENCE + STATIC + BATCH, default=["SuperLU"]
    )
    parser.add_argument("--block", type=int, default=8, help="Frequencies per Batch-* block")
    parser.add_argument(
        "--cuda-replay",
        action="store_true",
        help="Use CUDA for compensated Static-*, Batch-* and Shifted-8 residual screening",
    )
    parser.add_argument("--hz", nargs="+", type=float, default=HZ)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument(
        "--response-rtol",
        type=float,
        default=RESPONSE_RTOL,
        help="Field and detector-vector tolerance",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Request at least one repeat after warmup")

    from research.sparse_solvers.industrial_data import suite

    with record("gyro", vars(args)) as output:
        benchmark(suite("gyro"), output, **vars(args))


def benchmark(
    problem,
    output,
    methods,
    hz=HZ,
    repeat=3,
    rtol=1e-8,
    maxiter=60,
    response_rtol=RESPONSE_RTOL,
    block=8,
    cuda_replay=False,
):
    rows = []
    for trial in range(repeat + 1):
        for row in sweep(
            problem,
            methods,
            hz,
            trial=trial,
            maxiter=maxiter,
            rtol=rtol,
            response_rtol=response_rtol,
            block=block,
            cuda_replay=cuda_replay,
        ):
            rows.append(row)
            print(
                f"{trial} {row['method']:<17} {row['hz']:7.1f} Hz {row['total_ms']:9.2f} ms "
                f"{row['steps']:3} it  info={row['info']}  r={row['residual']:.2e}  "
                f"Δx={row['forward']:.2e}  Δy={row['output_error']:.2e}  "
                f"{'OK' if row['passed'] else 'MISS'}",
                flush=True,
            )
            if row["hz"] == hz[-1]:
                write_csv(output / "gyro.csv", rows)


if __name__ == "__main__":
    main()
