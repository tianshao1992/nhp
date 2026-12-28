"""静止失谐整盘 / Cyclic Ritz bases, with optional blade stiffness directions."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh

from nhp.fem.mistuning import WaveBasis
from papers.disk import factor


@dataclass
class Sector:
    """Uncondensed local xyz matrices. t1 maps independent DOFs in the following sector."""

    k: object
    m: object
    blade: object
    t0: object
    t1: object
    force: np.ndarray
    tip: int

    def trace(self, n, count):
        if n == 0 or 2 * n == count:
            return self.t0 + (1 if n == 0 else -1) * self.t1
        return self.t0 + np.exp(-2j * np.pi * n / count) * self.t1

    def expand(self, q):
        return self.t0 @ q + self.t1 @ np.roll(q, -1, axis=1)

    def assemble(self, f):
        return self.t0.T @ f + np.roll(self.t1.T @ f, 1, axis=1)


def augment(v, block, mass):
    """两遍再正交化 / Drop dependent loads before normalizing with consistent mass."""
    norms = np.linalg.norm(block, axis=0)
    if not np.any(norms):
        return v
    u = block[:, norms > 0] / norms[norms > 0]
    for _ in range(2):
        u -= v @ (v.conj().T @ (mass @ u))
        q, s, _ = np.linalg.svd(u, full_matrices=False)
        u = q[:, s > 1e-10]
        if not u.size:
            return v
        L = np.linalg.cholesky(u.conj().T @ (mass @ u))
        u = np.linalg.solve(L, u.conj().T).conj().T
    return np.column_stack([v, u])


def ritz(v, k, m):
    lam, r = eigh(v.conj().T @ (k @ v), v.conj().T @ (m @ v))
    return lam, v @ r


def reduce(sector, count, *, solver="scipy", modes=None, steps=3, enrich=3, seed=2):
    """Return a reduced ring and its free-coordinate shapes.

    modes selects shift-invert normal modes. Otherwise build a block inverse
    Krylov basis from real/imaginary pressure and the observation force. Include
    the stiffness forces of the first enrich Ritz modes of the seed wave.
    """
    dim = sector.t0.shape[1]
    if count < 2 or steps < 1 or enrich < 0 or (modes is not None and not 1 <= modes <= dim):
        raise ValueError("Invalid sector count or reduction order")
    # ARPACK cannot extract N−1 complex modes. Only densify small teaching models.
    near_full = modes is not None and modes >= dim - 1
    if near_full and dim > 512:
        raise ValueError("Request fewer modes for a sparse sector")
    seed = min(seed % count, (-seed) % count)
    order = [seed] + [j for j in range(count // 2 + 1) if j != seed]
    probe = np.zeros(len(sector.force))
    probe[sector.tip] = 1
    loads = np.column_stack([sector.force.real, sector.force.imag, probe])
    vectors = {}
    freqs = {}
    for n in order:
        t = sector.trace(n, count)
        k, m = ((t.conj().T @ a @ t).tocsr() for a in (sector.k, sector.m))
        if near_full:
            lam, v = eigh(k.toarray(), m.toarray(), subset_by_index=(0, modes - 1))
        elif modes is not None:
            with factor(k, solver) as solve:
                inverse = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
                lam, v = eigsh(
                    k,
                    M=m,
                    k=modes,
                    sigma=0.0,
                    OPinv=inverse,
                    v0=np.random.default_rng(10).normal(size=k.shape[0]),
                    tol=1e-10,
                )
                # 复重根可能不正交 / Restore VᴴMV=I also within repeated eigenspaces.
                lam, v = ritz(v, k, m)
        else:
            with factor(k, solver) as solve:
                x = t.conj().T @ loads
                v = np.empty((len(x), 0), dtype=t.dtype)
                for _ in range(steps):
                    p = v.shape[1]
                    v = augment(v, solve(x), m)
                    if v.shape[1] == p:
                        break
                    x = m @ v[:, p:]
                if enrich:
                    if n == seed:
                        _, u = ritz(v, k, m)
                        source = t @ u[:, :enrich]
                        work = sector.blade @ np.column_stack([source.real, source.imag])
                    v = augment(v, solve(t.conj().T @ work), m)
                lam, v = ritz(v, k, m)
        freqs[n] = lam
        vectors[n] = v
        if n and 2 * n != count:
            freqs[count - n] = lam
            vectors[count - n] = v.conj()
    sizes = {len(x) for x in freqs.values()}
    if len(sizes) != 1:
        raise ValueError(f"Unequal wave ranks {sizes}. Reduce the requested block order.")
    free = np.stack([vectors[n] for n in range(count)])
    lifted = [sector.trace(n, count) @ free[n] for n in range(count)]
    lam = np.stack([freqs[n] for n in range(count)])
    return WaveBasis.project(lam, lifted, sector.blade, sector.force, sector.tip), free
