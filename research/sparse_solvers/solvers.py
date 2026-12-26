"""同矩阵、同右端 / Warm-library timings with host input and host output."""

from contextlib import contextmanager
from inspect import signature
from time import perf_counter

import numpy as np
from scipy.sparse import issparse, linalg

from nhp.fem import PCG, _cudss, _pardiso, block_pcg, box_solve
from research.sparse_solvers.graph import graph_solver
from research.sparse_solvers.threaded import threaded

PRECONDITIONER = {"Checked": "jacobi", "V": "amg", "Nodal": "nodal3"}
CHECKED = {f"{device}-{name}" for name in PRECONDITIONER for device in ("CPU", "GPU")}
BLOCK = {"CPU-Block", "GPU-Block"}
ELASTIC = {
    f"{device}-{label}{k}": (name, k)
    for device in ("CPU", "GPU")
    for label, name in (
        ("Elastic", "elastic"),
        ("Additive", "elastic-additive"),
        ("Damped", "elastic-block"),
    )
    for k in (3, 6)
}


def elasticity_methods(device, additive, block=False):
    """Keep the original four controls. 可选对照同一粗空间下的不同平滑器。"""
    prefix = "GPU" if device == "cuda" else "CPU"
    names = ["Nodal", "V", "Elastic3", "Elastic6"]
    if additive:
        names.extend(("Checked", "Additive3", "Additive6"))
    if block:
        names.extend(("Damped3", "Damped6"))
    return [f"{prefix}-{name}" for name in names]


def _cg(a, method):
    """Prepare one fixed preconditioner. 每列从零开始，独立求解。"""
    gpu = method == "GPU-J"
    if gpu:
        import cupy as xp
        from cupyx.scipy.sparse import csr_matrix
        from cupyx.scipy.sparse import linalg as ops

        a = csr_matrix(a)
    else:
        xp, ops = np, linalg
    pre = None
    if method in ("CPU-J", "GPU-J"):
        inv = 1 / a.diagonal()
        pre = ops.LinearOperator(a.shape, matvec=lambda r: inv * r, dtype=a.dtype)
    elif method == "CPU-AMG":
        import pyamg

        # Fixed symmetric V-cycle. Control PyAMG's random spectral estimates.
        state = np.random.get_state()
        try:
            np.random.seed(42)
            ml = pyamg.smoothed_aggregation_solver(a, symmetry="symmetric")
        finally:
            np.random.set_state(state)
        pre = ml.aspreconditioner(cycle="V")
    elif method != "CPU-CG":
        raise ValueError(method)
    if gpu:
        xp.cuda.get_current_stream().synchronize()
    # CuPy 13 uses tol, newer versions follow SciPy's rtol.
    tolerance = "rtol" if "rtol" in signature(ops.cg).parameters else "tol"

    def column(b, rtol, maxiter):
        steps = 0

        def count(_):
            nonlocal steps
            steps += 1

        x, info = ops.cg(
            a, xp.asarray(b), **{tolerance: rtol}, atol=0.0, maxiter=maxiter, M=pre, callback=count
        )
        if info < 0:
            raise ArithmeticError(f"cg breakdown {info}")
        return (x.get() if gpu else x), steps

    return column


@contextmanager
def backend(a, width, method, *, modes=None, checks=None):
    if method == "cuDSS":
        with _cudss.factor(a, width) as solve:
            yield solve, True
    elif method.startswith("PARDISO-"):
        with _pardiso.factor(a, threads=int(method.split("-")[1])) as solve:
            yield solve, True
    elif method == "SuperLU":
        yield linalg.splu(a.tocsc(), permc_spec="MMD_AT_PLUS_A").solve, True
    elif method == "GPU-Graph":
        with graph_solver(a) as solve:
            yield solve, False
    elif method in CHECKED or method in ELASTIC:
        if method in ELASTIC:
            name, count = ELASTIC[method]
        else:
            name, count = PRECONDITIONER[method.split("-")[1]], 0
        if count and (modes is None or modes.ndim != 2 or modes.shape[1] < count):
            raise ValueError(f"{method} requires {count} displacement candidates")
        solver = PCG(
            a,
            preconditioner=name,
            candidates=modes[:, :count] if count else None,
            cuda=method.startswith("GPU-"),
        )

        def column(b, rtol, maxiter):
            result = solver.solve(b, rtol=rtol, maxiter=maxiter)
            if checks is not None:
                checks.append((result.converged, result.residual, result.scaled_residual))
            return result.x, result.steps

        yield column, False
    elif method.startswith("Torch-J-"):
        with threaded(a, threads=int(method.split("-")[2])) as solve:
            yield solve, False
    else:
        yield _cg(a, method), False


def errors(system, x):
    """Worst RHS per metric, recompute Ax in float64. 真残差独立于递推残差。"""
    a, b, ref = system.a, system.b, system.reference
    if x.shape != b.shape or not np.isfinite(x).all():
        raise ArithmeticError("Invalid solution")

    def norm(v):
        return np.linalg.norm(v, axis=0)

    r = b - a @ x
    e = x - ref
    if np.any(norm(b) == 0) or np.any(norm(ref) == 0):
        raise ValueError("Use nonzero loads and references for relative errors")
    energy = np.sum(e * (a @ e), axis=0) / np.sum(ref * b, axis=0)
    # 核对量纲差异与物理输出 / Do not hide weak equations behind large loads.
    scale = 1 / np.sqrt(a.diagonal()[:, None])
    c = system.observer
    output = corrected_output = None
    if c is not None:
        truth = c @ ref
        size = norm(truth)
        if np.any(size == 0):
            raise ValueError("Relative output error needs nonzero reference outputs")
        output = np.max(norm(c @ e) / size)
        # Collocated ports only. For symmetric A, the remaining error is Eᵀ A E.
        # 用已有响应列作伴随。只校正端口柔度，保留原位移误差和验收结论。
        if c.shape == b.T.shape and np.array_equal(c.toarray() if issparse(c) else c, b.T):
            corrected = c @ x + x.T @ r
            corrected_output = np.max(norm(corrected - truth) / size)
    return dict(
        residual=np.max(norm(r) / norm(b)),
        scaled_residual=np.max(norm(scale * r) / norm(scale * b)),
        output=output,
        corrected_output=corrected_output,
        forward=np.max(norm(e) / norm(ref)),
        energy=np.sqrt(np.max(abs(energy))),
    )


def verified_errors(system, x, checks):
    """Combine independent errors with solver checks, keeping the worse residuals."""
    err = errors(system, x)
    accepted = True
    # A plain CSR product can round a large cancelling force to zero.
    # 补偿复核若拒绝某一列，整批不得由普通重算重新判为通过。
    for converged, raw, scaled in checks:
        accepted &= converged
        err["residual"] = max(err["residual"], raw)
        err["scaled_residual"] = max(err["scaled_residual"], scaled)
    return err, accepted


def measure(system, method, trial, *, maxiter=1500, rtol=1e-8, modes=None):
    a, b = system.a, system.b
    steps = []
    checks = []
    start = perf_counter()
    if method in BLOCK:
        solver = PCG(a, preconditioner="amg", cuda=method.startswith("GPU"))
        ready = perf_counter()
        out = block_pcg(solver, b, rtol=rtol, maxiter=maxiter)
        done = perf_counter()
        checks.append((out.converged, out.residual.max(), out.scaled_residual.max()))
        x = out.x
        steps.append(out.steps)
        del solver
    elif method in {"CPU-DST", "GPU-DST"}:
        if system.box is None or b.shape[1] != 1:
            raise ValueError("DST requires a single-load 3D Dirichlet box")
        side, shift = system.box
        ready = perf_counter()
        x = box_solve(b.reshape((side,) * 3), shift=shift, cuda=method == "GPU-DST").reshape(-1, 1)
        done = perf_counter()
    else:
        with backend(a, b.shape[1], method, modes=modes, checks=checks) as (solve, direct):
            ready = perf_counter()
            if direct:
                x = solve(b)
            else:
                x = np.empty_like(b)
                for j in range(b.shape[1]):
                    x[:, j], it = solve(b[:, j], rtol, maxiter)
                    steps.append(it)
            done = perf_counter()
    stop = perf_counter()
    err, accepted = verified_errors(system, x, checks)
    return dict(
        case=system.name,
        n=len(b),
        nnz=a.nnz,
        columns=b.shape[1],
        condition=system.condition,
        method=method,
        trial=trial,
        rtol=rtol,
        maxiter=maxiter,
        steps=sum(steps),
        capped=sum(i == maxiter for i in steps),
        setup_ms=(ready - start) * 1e3,
        solve_ms=(done - ready) * 1e3,
        total_ms=(stop - start) * 1e3,
        **err,
        passed=bool(
            accepted
            and err["residual"] <= rtol
            and (method not in CHECKED | BLOCK | ELASTIC.keys() or err["scaled_residual"] <= rtol)
        ),
    )
