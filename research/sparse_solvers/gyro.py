"""Butterfly gyro / 复动刚度逐频分解与实静刚度预条件 GMRES。

https://sparse.tamu.edu/Oberwolfach (gyro/README.txt, gyro.C.names).
The ANSYS benchmark models structural forcing only. With exp(iωt),
[(1+iωβ) K - ω² M] x = B F, y = C x. C selects detector displacements.
"""

import argparse
from time import perf_counter

import numpy as np
from numpy.linalg import norm
from scipy.sparse import linalg

from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record
from research.sparse_solvers.solvers import backend

HZ = (1800, 2300, 2384, 2398.8, 2600)
FORCE_N = 0.055e-6
BETA_S = 1e-6
METHODS = ("SuperLU", "PARDISO-8", "cuDSS")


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


def sweep(problem, methods=("SuperLU",), hz=HZ, *, trial=0, rtol=1e-8, maxiter=60):
    """Sum total_ms by method and trial. 分解 K 计入首点，退出上下文计入末点。

    Each direct solve factors its own complex D. Exclude assembly, data loading
    and verification. Include host/device transfers for every cuDSS application.
    """
    if not hz or not methods or maxiter < 1 or not 0 < rtol < 1:
        raise ValueError("Choose frequencies, methods, positive steps and 0 < rtol < 1")
    if not set(methods) <= set(METHODS) or not np.all(np.isfinite(hz)) or min(hz) <= 0:
        raise ValueError("Expected a real factor backend and positive finite frequencies")
    aux = problem["aux"]
    k, m = problem["A"].tocsr(), aux["M"].tocsr()
    k.sort_indices()
    b = FORCE_N * aux["B"].toarray().ravel()
    refs = {}

    def run(method, solve=None):
        rows = []
        for f in hz:
            w = 2 * np.pi * f
            d = (1 + 1j * w * BETA_S) * k - w**2 * m
            start = perf_counter()
            if solve is None:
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
            rows.append(
                dict(
                    method=method,
                    trial=trial,
                    hz=f,
                    rtol=rtol,
                    maxiter=maxiter,
                    steps=steps,
                    info=info,
                    residual=residual,
                    passed=bool(residual <= rtol),
                    setup_ms=(ready - start) * 1e3,
                    solve_ms=(done - ready) * 1e3,
                    total_ms=total * 1e3,
                    **_outputs(aux, x, refs[f]),
                )
            )
        return rows

    yield from run("Complex-SuperLU")
    j = trial % len(methods)
    for method in methods[j:] + methods[:j]:
        start = perf_counter()
        with backend(k, 2, method) as (solve, _):
            setup = (perf_counter() - start) * 1e3
            rows = run(f"GMRES-{method}", solve)
            end = perf_counter()
            del solve
        rows[-1]["total_ms"] += (perf_counter() - end) * 1e3
        rows[0]["setup_ms"] = setup
        rows[0]["total_ms"] += setup
        yield from rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["SuperLU"])
    parser.add_argument("--hz", nargs="+", type=float, default=HZ)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument("--rtol", type=float, default=1e-8)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Request at least one repeat after warmup")

    from research.sparse_solvers.industrial_data import suite

    with record("gyro", vars(args)) as output:
        benchmark(suite("gyro"), output, **vars(args))


def benchmark(problem, output, methods, hz=HZ, repeat=3, rtol=1e-8, maxiter=60):
    rows = []
    for trial in range(repeat + 1):
        for row in sweep(problem, methods, hz, trial=trial, maxiter=maxiter, rtol=rtol):
            rows.append(row)
            print(
                f"{trial} {row['method']:<17} {row['hz']:7.1f} Hz {row['total_ms']:9.2f} ms "
                f"{row['steps']:3} it  r={row['residual']:.2e}  Δy={row['output_error']:.2e}  "
                f"{'OK' if row['passed'] else 'MISS'}",
                flush=True,
            )
        write_csv(output / "gyro.csv", rows)


if __name__ == "__main__":
    main()
