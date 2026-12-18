"""固定界面 Craig–Bampton / Real SPD interior, independent physical boundary DOFs."""

from contextlib import contextmanager
from numbers import Integral
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, splu


@contextmanager
def _cuda_factor(k, rhs):
    """GPU 仅求解线性系统 / Import the optional dependency only on the CUDA path."""
    try:
        from nvmath.sparse.advanced import DirectSolver, DirectSolverMatrixType
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("CUDA reduction requires nvmath-python and cuDSS") from exc

    options = {"sparse_system_type": DirectSolverMatrixType.SPD, "blocking": True}
    with DirectSolver(k, rhs, options=options) as solver:
        solver.plan()
        solver.factorize()
        yield solver


def _extra_modes(r, phi, m):
    """去掉重复方向 / Mass-orthogonalize the first dynamic correction."""
    mr = m @ r
    # 按列归一化 / Preserve independent directions even for very weakly coupled ports.
    lengths = np.sqrt(np.sum(r * mr, axis=0))
    active = lengths > 0
    if not active.any():
        return r[:, :0]
    z = (r[:, active] - phi @ (phi.T @ mr[:, active])) / lengths[active]
    values, axes = np.linalg.eigh(z.T @ (m @ z))
    keep = values > 1e-12 * max(1.0, values[-1])
    return z @ (axes[:, keep] / np.sqrt(values[keep]))


def _residual(lhs, rhs):
    """最差列的相对残差 / Avoid masking a weakly coupled interface coordinate."""
    scale = np.maximum(np.linalg.norm(rhs, axis=0), np.finfo(float).tiny)
    return np.max(np.linalg.norm(lhs - rhs, axis=0) / scale)


def _fixed_modes(k, m, solve, count):
    """保留完整重根 / Check the gap to one additional fixed-interface eigenvalue."""
    v0 = np.random.default_rng(1).standard_normal(k.shape[0])
    inv = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
    wanted = min(count + 1, k.shape[0] - 1)
    lam, phi = eigsh(k, M=m, k=wanted, sigma=0.0, OPinv=inv, v0=v0)
    # ARPACK requires k < n. If all but one mode are retained, get the largest separately.
    if count == wanted:
        last = eigsh(k, M=m, k=1, which="LA", v0=v0, return_eigenvectors=False)
        lam = np.append(lam, last)
    if not np.all(lam > 0):
        raise ArithmeticError("fixed-interface eigenvalues must be positive")
    if lam[count] - lam[count - 1] <= 1e-8 * lam[count]:
        raise ValueError("modes splits a repeated or clustered eigenvalue, retain the whole group")
    return lam[:count], phi[:, :count]


def craig_bampton(fe, boundary, modes, *, cuda=False, enrich=False):
    """x = V [u_b, eta]. First columns follow the supplied boundary order.

    Kii Ψ = −Kib, Kii Φ = Mii Φ Λ. With enrich=True append the independent
    part of R solving Kii R = Mib + Mii Ψ. Return V, fixed-interface Hz and diagnostics.
    假设已消除约束和刚体模态。Kii, Mii must be real symmetric positive definite.
    cuda=True uses cuDSS inverse actions with ARPACK still iterating on the CPU.
    """
    b = np.asarray(boundary)
    n = fe.K.shape[0]
    if (
        b.ndim != 1
        or b.dtype.kind not in "iu"
        or not 0 < len(b) < n
        or b.min() < 0
        or b.max() >= n
        or np.unique(b).size != len(b)
    ):
        raise ValueError("Expected distinct physical boundary DOFs")
    i = np.setdiff1d(np.arange(n), b)
    if isinstance(modes, bool) or not isinstance(modes, Integral) or not 0 < modes < len(i):
        raise ValueError("Choose fewer modes than interior coordinates")
    k = fe.K[i][:, i]
    m = fe.M[i][:, i]
    for a in (k, m):
        if np.linalg.norm((a - a.T).data) > 1e-12 * np.linalg.norm(a.data):
            raise ValueError("Symmetric interior matrices required")
    k.sort_indices()
    rhs = -fe.K[i][:, b].toarray(order="F")

    def inertia(psi):
        # 频率平方的一阶系数 / Kii R = Mib + Mii Psi.
        return np.asfortranarray(fe.M[i][:, b].toarray() + m @ psi)

    start = perf_counter()
    if cuda:
        # nvmath 1.1 fixes RHS shape at planning. Use a separate plan for vectors.
        with _cuda_factor(k, rhs) as solver:
            psi = solver.solve()
            if enrich:
                correction_rhs = inertia(psi)
                solver.reset_operands(b=correction_rhs)
                correction = solver.solve()
        split = perf_counter()
        with _cuda_factor(k, np.zeros(len(i))) as solver:

            def solve(x):
                solver.reset_operands(b=np.ascontiguousarray(x))
                return solver.solve()

            lam, phi = _fixed_modes(k, m, solve, modes)
    else:
        lu = splu(k.tocsc(), permc_spec="MMD_AT_PLUS_A")
        psi = lu.solve(rhs)
        if enrich:
            correction_rhs = inertia(psi)
            correction = lu.solve(correction_rhs)
        split = perf_counter()
        lam, phi = _fixed_modes(k, m, lu.solve, modes)
    end = perf_counter()

    # 检验静力、模态与修正方程 / Check each right-hand side before projection.
    stats = {
        "static_s": split - start,
        "modes_s": end - split,
        "static_residual": _residual(k @ psi, rhs),
        "modal_residual": _residual(k @ phi, (m @ phi) * lam),
    }
    if not (stats["static_residual"] < 1e-8 and stats["modal_residual"] < 1e-6):
        raise ArithmeticError(f"check Kii, Mii and the solve, got {stats}")
    if enrich:
        stats["correction_residual"] = _residual(k @ correction, correction_rhs)
        if not stats["correction_residual"] < 1e-8:
            raise ArithmeticError("inaccurate dynamic constraint correction")
        phi = np.column_stack((phi, _extra_modes(correction, phi, m)))

    # 恢复物理行序 / Columns start with the requested boundary displacements.
    v = np.zeros((n, len(b) + phi.shape[1]))
    v[b, : len(b)] = np.eye(len(b))
    v[i, : len(b)] = psi
    v[i, len(b) :] = phi
    return v, np.sqrt(lam) / (2 * np.pi), stats
