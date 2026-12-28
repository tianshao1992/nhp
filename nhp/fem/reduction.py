"""固定界面 Craig–Bampton / Real SPD interior, independent physical boundary DOFs."""

from contextlib import nullcontext
from numbers import Integral
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from ._symmetry import symmetric
from .residual import _action_error, _column_norms, _sum_actions


def _factor(k, width, cuda, pardiso_threads):
    """复用一次分解 / Same solve(b) for blocks and ARPACK vectors."""
    if pardiso_threads is not None:
        if cuda:
            raise ValueError("Choose either cuda or pardiso_threads")
        from ._pardiso import factor

        return factor(k, pardiso_threads)
    if cuda:
        from ._cudss import factor

        return factor(k, width)
    return nullcontext(splu(k.tocsc(), permc_spec="MMD_AT_PLUS_A").solve)


def _extra_modes(r, phi, m):
    """去掉重复方向 / Mass-orthogonalize the first dynamic correction."""
    # Balance before forming the mass energy: even r.T @ r may round to zero.
    peak = np.max(np.abs(r), axis=0)
    active = peak > 0
    if not active.any():
        return r[:, :0]
    z = r[:, active]
    z /= peak[active]
    mz = m @ z
    energy = np.einsum("ij,ij->j", z, mz)
    if not np.all((energy > 0) & np.isfinite(energy)):
        raise ArithmeticError("Expected finite positive mass for each nonzero correction")
    z -= phi @ (phi.T @ mz)
    z /= np.sqrt(energy)
    values, axes = np.linalg.eigh(z.T @ (m @ z))
    keep = values > 1e-12 * max(1.0, values[-1])
    return z @ (axes[:, keep] / np.sqrt(values[keep]))


def _relative(error, scale):
    if not np.isfinite(scale).all() or np.any((scale == 0) & (error != 0)):
        return np.inf
    return np.max(error / np.where(scale == 0, 1.0, scale))


def _balance(k, x, b, tol, *, mass=None):
    """Check Kx = b + M y diag(s) without hiding cancellation in either side."""
    risk = _action_error(k, x) + np.finfo(float).eps * _column_norms(b)
    if mass is None:
        rhs = b
    else:
        m, y, s = mass
        rhs = b + (m @ y) * s
        risk += _action_error(m, y) * abs(s)
    defect = rhs - k @ x
    size, goal = _column_norms(defect), tol * _column_norms(rhs)
    # The right-hand side also sets the tolerance. Replay questionable
    # columns only, before reducing to the worst relative residual.
    safe = 2 * risk < np.minimum(goal, abs(size - goal))
    for j in np.flatnonzero(~safe):
        terms = [(-1, k, x[:, j])]
        if mass is not None:
            terms.append((s[j], m, y[:, j]))
            rhs[:, j] = _sum_actions(b[:, j], terms[-1])
        defect[:, j] = _sum_actions(b[:, j], *terms)
    return _relative(_column_norms(defect), _column_norms(rhs))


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


def craig_bampton(fe, boundary, modes, *, cuda=False, enrich=False, pardiso_threads=None):
    """x = V [u_b, eta]. First columns follow the supplied boundary order.

    Kii Ψ = −Kib, Kii Φ = Mii Φ Λ. With enrich=True append the independent
    part of R solving Kii R = Mib + Mii Ψ. Return V, fixed-interface Hz and diagnostics.
    假设已消除约束和刚体模态。Kii, Mii must be real symmetric positive definite.
    默认 SuperLU。Select cuDSS with cuda=True or oneMKL PARDISO with a positive
    pardiso_threads count and MKL_RT pointing to the LP64 runtime. ARPACK stays on CPU.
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
        if not symmetric(a):
            raise ValueError("Symmetric interior matrices required")
    k.sort_indices()
    rhs = -fe.K[i][:, b].toarray(order="F")

    start = perf_counter()
    with _factor(k, len(b), cuda, pardiso_threads) as solve:
        psi = solve(rhs)
        if enrich:
            mib = fe.M[i][:, b].toarray()
            correction_rhs = np.asfortranarray(mib + m @ psi)
            correction = solve(correction_rhs)
        split = perf_counter()
        lam, phi = _fixed_modes(k, m, solve, modes)
    end = perf_counter()

    # 检验静力、模态与修正方程 / Check each right-hand side before projection.
    stats = {
        "static_s": split - start,
        "modes_s": end - split,
        "static_residual": _balance(k, psi, rhs, 1e-8),
        "modal_residual": _balance(k, phi, np.zeros_like(phi), 1e-6, mass=(m, phi, lam)),
    }
    if not (stats["static_residual"] < 1e-8 and stats["modal_residual"] < 1e-6):
        raise ArithmeticError(f"check Kii, Mii and the solve, got {stats}")
    if enrich:
        stats["correction_residual"] = _balance(
            k, correction, mib, 1e-8, mass=(m, psi, np.ones(len(b)))
        )
        if not stats["correction_residual"] < 1e-8:
            raise ArithmeticError("inaccurate dynamic constraint correction")
        phi = np.column_stack((phi, _extra_modes(correction, phi, m)))

    # 恢复物理行序 / Columns start with the requested boundary displacements.
    v = np.zeros((n, len(b) + phi.shape[1]))
    v[b, : len(b)] = np.eye(len(b))
    v[i, : len(b)] = psi
    v[i, len(b) :] = phi
    return v, np.sqrt(lam) / (2 * np.pi), stats
