"""全阶失谐平衡 / Static wave inverses plus a coarse dynamic correction."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np

from papers.disk import factor


@contextmanager
def static_inverse(sector, count, solver="scipy"):
    """Factor real, reciprocal tuned stiffness, solving conjugate waves in pairs."""
    with ExitStack() as stack:
        solvers = []
        for j in range(count // 2 + 1):
            t = sector.trace(j, count)
            k = t.conj().T @ sector.k @ t
            solvers.append(stack.enter_context(factor(k, solver)))

        def solve(rhs):
            if np.shape(rhs) != (sector.t0.shape[1], count):
                raise ValueError("Expected one full set of independent loads per sector")
            # A static stiffness has conjugate wave partners. This does not hold for Z(ω).
            data = np.fft.ifft(rhs, axis=1, norm="ortho")
            for j, apply in enumerate(solvers):
                if j == 0 or 2 * j == count:
                    u = apply(np.c_[data[:, j].real, data[:, j].imag])
                    data[:, j] = u[:, 0] + 1j * u[:, 1]
                else:
                    u = apply(np.c_[data[:, j], data[:, -j].conj()])
                    data[:, j], data[:, -j] = u[:, 0], u[:, 1].conj()
            return np.fft.fft(data, axis=1, norm="ortho")

        yield solve


@dataclass
class Check:
    tips: np.ndarray
    residuals: list[float]
    converged: bool
    state: np.ndarray | None = None


def action(sector, delta, loss, y, w2, feedback=None):
    """Z(ω)y in independent physical coordinates, w2 is the squared angular frequency."""
    u = sector.expand(y)
    elastic = sector.k @ u + (sector.blade @ u) * delta
    forces = (1 + 1j * loss) * elastic - w2 * (sector.m @ u)
    if feedback is not None:
        forces += feedback.apply(u)
    return sector.assemble(forces)


def balance(
    sector,
    basis,
    free,
    inverse,
    delta,
    eo,
    hz,
    loss,
    *,
    modes=3,
    tol=1e-6,
    limit=16,
    correct=True,
    feedback=None,
    keep_state=False,
):
    """Recover every physical DOF and measure ||f−Zq||₂/||f||₂ after every update.

    correct=False uses the same initial coarse solution and static inverse, but
    omits the dynamic correction after each update. Retain the failure history.
    """
    if not (np.isfinite([hz, loss, tol]).all() and hz >= 0 and loss > 0 and tol > 0 and limit >= 0):
        raise ValueError("Invalid frequency, loss or iteration budget")
    k, _, _ = basis.system(delta, eo, modes=modes)
    n = len(delta)
    v = free[:, :, :modes]
    if v.shape != (n, sector.t0.shape[1], modes):
        raise ValueError("Expected free-coordinate shapes for every retained wave")
    w2 = (2 * np.pi * hz) ** 2
    z = 1 + 1j * loss
    small = z * k - w2 * np.eye(len(k))
    if feedback is not None:
        small += feedback.project(sector, v)
    phase = np.exp(-2j * np.pi * eo * np.arange(n) / n)
    load = sector.assemble(sector.force[:, None] * phase)
    scale = np.linalg.norm(load)
    if not 0 < scale < np.inf:
        raise ValueError("Expected a nonzero finite assembled force")

    def coarse(r):
        # Only the correction is reduced. Test residuals in free physical coordinates.
        wave = np.fft.ifft(r, axis=1, norm="ortho")
        rhs = np.einsum("jdk,dj->jk", v.conj(), wave)
        c = np.linalg.solve(small, rhs.ravel()).reshape(n, modes)
        return np.fft.fft(np.einsum("jdk,jk->dj", v, c), axis=1, norm="ortho")

    y = coarse(load)
    history = []
    for iteration in range(limit + 1):
        r = load - action(sector, delta, loss, y, w2, feedback)
        relative = float(np.linalg.norm(r) / scale)
        history.append(relative)
        if not np.isfinite(relative) or relative <= tol or relative > 1e8 or iteration == limit:
            break
        step = inverse(r) / z
        if correct:
            step += coarse(r - action(sector, delta, loss, step, w2, feedback))
        y += step
    return Check(sector.expand(y)[sector.tip], history, relative <= tol, y if keep_state else None)
