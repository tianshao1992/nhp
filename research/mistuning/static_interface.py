"""静态周期界面 / One real interior factor for repeated tuned annulus solves."""

from contextlib import contextmanager

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from nhp.fem.cyclic import blocks
from papers.disk import factor


def _condense(solve, g0, g1, s0, s1, extension):
    """Eliminate interior DOFs in panels. Keep only the constant and forward blocks."""
    for first in range(0, len(s0), 48):
        cols = slice(first, first + 48)
        # Cache only on request. No explicit inverse in either path.
        y = solve(g0[:, cols].toarray())
        if extension is not None:
            extension[0][:, cols] = y
        s0[:, cols] -= g0.T @ y
        y = solve(g1[:, cols].toarray())
        if extension is not None:
            extension[1][:, cols] = y
        s0[:, cols] -= g1.T @ y
        s1[:, cols] -= g0.T @ y
    if np.linalg.norm(s0 - s0.T) > 1e-9 * np.linalg.norm(s0):
        raise ArithmeticError("Asymmetric interface Schur complement")
    return 0.5 * (s0 + s0.T), s1


@contextmanager
def inverse(sector, count, solver="scipy", *, cache=False):
    """Real SPD sector stiffness. Factor one dense interface per independent wave.

    Only suitable for a modest interface. Its factors cost O(count × n_edge²).
    cache=True keeps two n_inside × n_edge arrays to save one interior solve.
    """
    if (
        isinstance(count, bool)
        or not isinstance(count, (int, np.integer))
        or count < 1
        or any(np.iscomplexobj(t) for t in (sector.k, sector.t0, sector.t1))
    ):
        raise ValueError("Expected a nonempty real periodic reference problem")
    if not np.linalg.norm((sector.k - sector.k.T).data) <= 1e-10 * np.linalg.norm(sector.k.data):
        raise ValueError("Expected a symmetric sector stiffness")
    size = sector.t0.shape[1]
    edge = np.unique(sector.t1.nonzero()[1])
    inside = np.setdiff1d(np.arange(size), edge)
    if not len(edge) or not len(inside):
        raise ValueError("Expected a nonempty interior and periodic trace")
    diag, forward = blocks(sector.k, sector.t0, sector.t1)
    a = diag[inside][:, inside].tocsr()
    g0 = diag[inside][:, edge].tocsr()
    g1 = forward[inside][:, edge].tocsr()
    h0 = diag[edge][:, edge].toarray()
    h1 = forward[edge][:, edge].toarray()
    extension = tuple(np.empty(g0.shape, order="F") for _ in range(2)) if cache else None
    with factor(a, solver) as solve:
        s0, s1 = _condense(solve, g0, g1, h0, h1, extension)
        factors = []
        for j in range(count // 2 + 1):
            z = np.exp(2j * np.pi * j / count)
            s = s0 + z * s1 + z.conjugate() * s1.T
            factors.append(cho_factor(s, lower=True))

        def apply(rhs, *, reuse=cache):
            if np.shape(rhs) != (size, count) or np.iscomplexobj(rhs) or not np.isfinite(rhs).all():
                raise ValueError("Expected finite real independent loads by sector")
            x = solve(rhs[inside])
            load = rhs[edge] - g0.T @ x - np.roll(g1.T @ x, 1, axis=1)
            q = np.fft.rfft(load, axis=1)
            for j, matrix in enumerate(factors):
                q[:, j] = cho_solve(matrix, q[:, j])
            result = np.empty((size, count))
            b = np.fft.irfft(q, n=count, axis=1)
            result[edge] = b
            next_edge = np.roll(b, -1, axis=1)
            if reuse:
                if extension is None:
                    raise ValueError("Request cache=True when preparing the inverse")
                result[inside] = x - extension[0] @ b - extension[1] @ next_edge
            else:
                result[inside] = solve(rhs[inside] - g0 @ b - g1 @ next_edge)
            return result

        yield apply
