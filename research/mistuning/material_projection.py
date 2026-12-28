"""非周期切线投影 / Use conjugate waves to perform the large projection in real arithmetic."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from nhp.fem.mistuning import WaveBasis
from research.mistuning import aero, rotor_material
from research.mistuning.reduction import augment, ritz
from research.mistuning.rotating import LOSS
from research.mistuning.rotor_material import THERMAL, Assembly


def _paired(sector, free):
    """Only use the real path when the input basis itself fixes the conjugate gauge."""
    if np.iscomplexobj(sector.t0) or np.iscomplexobj(sector.t1):
        return False
    return all(np.array_equal(v, free[-j].conj()) for j, v in enumerate(free))


def _basis(sector, free, standing):
    n, _, rank = free.shape
    if not standing or not _paired(sector, free):
        return np.column_stack([sector.trace(j, n) @ v for j, v in enumerate(free)]), None
    # Ψ_j and Ψ_{−j} are paired. Store √2 Re Ψ_j, √2 Im Ψ_j in their places.
    w = np.empty((sector.t0.shape[0], n, rank))
    p = np.eye(n, dtype=complex)
    for j in range(n // 2 + 1):
        v = sector.trace(j, n) @ free[j]
        if j == 0 or 2 * j == n:
            w[:, j] = v.real
        else:
            w[:, j] = np.sqrt(2) * v.real
            w[:, -j] = np.sqrt(2) * v.imag
            p[np.ix_([j, -j], [j, -j])] = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    return w.reshape(len(w), -1), sparse.kron(p, sparse.eye(rank), format="csr")


def project_changes(sector, free, changes, *, standing=True):
    """Sum ΨᴴΔK_j Ψ with the physical phase of sector j. Stream one matrix at a time."""
    count, _, m = free.shape
    wave = np.repeat(np.arange(count), m)
    w, p = _basis(sector, free, standing)
    left = w.conj().T
    dk = np.zeros((len(wave), len(wave)), complex)
    for j, k in zip(range(count), changes, strict=True):
        h = left @ (k @ w)
        if p is not None:
            h = p.conj().T @ h @ p
        phase = np.exp(-2j * np.pi * j * wave / count)
        dk += np.outer(phase.conj(), phase) * h
    if not np.linalg.norm(dk - dk.conj().T) <= 1e-8 * np.linalg.norm(dk):
        raise ArithmeticError("Non-Hermitian stiffness change")
    return 0.5 * (dk + dk.conj().T) / count


def stiffness_difference(groups, relative_step, minus, plus, step):
    """Physical central difference, omitting the constant rotational softening."""
    for j, h in enumerate(relative_step):

        def tangent(u, e):
            model = Assembly(groups.blade, groups.disk, e)
            return model(u[:, j].reshape(groups.x.shape), THERMAL)[0]

        yield (tangent(plus, h) - tangent(minus, -h)) / (2 * step)


def impulse_changes(groups, base, impulse, count, *, pair=None):
    """Return physical tangent derivatives, one per sector, for mistuning blade 1."""
    if impulse.shape != (groups.x.size, count):
        raise ValueError("Expected one physical displacement derivative per sector")
    if pair is not None:
        step = 0.01
        minus, plus = pair
    else:
        step = 1e-3
        minus = base.reshape(-1, 1) - step * impulse
        plus = base.reshape(-1, 1) + step * impulse

    e = np.zeros(count)
    e[0] = step
    return stiffness_difference(groups, e, minus, plus, step)


def impulse_energy(sector, free, groups, base, impulse, *, pair=None):
    """First variation of the wave stiffness per unit change of blade 1.

    The factor N cancels the Fourier normalization already in WaveBasis.system.
    pair is an optional independent pair of re-equilibrated ±1% one-blade states.
    """
    changes = impulse_changes(groups, base, impulse, len(free), pair=pair)
    return len(free) * project_changes(sector, free, changes)


def stiffness_changes(sector, groups, delta, u):
    """Yield K_int(u_j, E_j) − S_Ω − K_0 in physical coordinates."""
    spin = rotor_material.spin_load(sector.m)
    for j, e in enumerate(delta):
        assembly = Assembly(groups.blade, groups.disk, e)
        k, _ = assembly(u[:, j].reshape(groups.x.shape), THERMAL)
        yield k - spin - sector.k


@dataclass
class AddedStiffness:
    """A + (1+iη)ΔK in physical and reduced coordinates for full.balance."""

    changes: tuple
    projected: np.ndarray
    feedback: aero.Feedback

    def apply(self, u):
        elastic = np.column_stack([dk @ v for dk, v in zip(self.changes, u.T, strict=True)])
        return self.feedback.apply(u) + (1 + 1j * LOSS) * elastic

    def project(self, sector, free):
        return self.feedback.project(sector, free) + (1 + 1j * LOSS) * self.projected


def directions(sector, free, changes, eo, solve):
    """One complex ring load serves all permutations of first-order material changes.

    changes[j] is dK_j / dd_0 in the physical coordinates of sector j.
    solve is the inverse of the tuned real ring on independent coordinates.
    """
    count = len(free)
    seed = eo % count
    mode = sector.trace(seed, count) @ free[seed, :, 0]
    phase = np.exp(-2j * np.pi * seed * np.arange(count) / count)
    load = np.column_stack([z * (dk @ mode) for z, dk in zip(phase, changes, strict=True)])
    rhs = sector.assemble(load)
    if not np.linalg.norm(rhs) > 0:
        raise ValueError("The chosen seed is insensitive to this stiffness change")
    q = solve(rhs.real) + 1j * solve(rhs.imag)
    check = sector.assemble(sector.k @ sector.expand(q)) - rhs
    if not np.linalg.norm(check) < 1e-7 * np.linalg.norm(rhs):
        raise ArithmeticError("Unresolved static material correction")
    return np.fft.ifft(q, axis=1, norm="ortho")


def enrich(sector, free, response):
    """Keep the total order fixed. Pair the forward and reciprocal material loads."""
    count, size, rank = free.shape
    if rank < 3 or response.shape != (size, count) or not np.isfinite(response).all():
        raise ValueError("Need matching correction waves and at least three modes per wave")
    lam = np.empty((count, rank))
    updated = np.empty(free.shape, dtype=complex)
    for j in range(count // 2 + 1):
        trace = sector.trace(j, count)
        k, m = (trace.conj().T @ a @ trace for a in (sector.k, sector.m))
        real = j == 0 or 2 * j == count
        v = free[j].real if real else free[j]
        if real:
            block = np.column_stack([response[:, j].real, response[:, j].imag])
        else:
            block = np.column_stack([response[:, j], response[:, -j].conj()])
        # Fall back to discarded original vectors for a rank-deficient correction.
        u = augment(v[:, :-2], block, m)
        if u.shape[1] < rank:
            u = augment(u, v[:, -2:], m)[:, :rank]
        if u.shape[1] != rank:
            raise ArithmeticError("Unresolved correction subspace")
        lam[j], updated[j] = ritz(u, k, m)
        if not real:
            lam[-j], updated[-j] = lam[j], updated[j].conj()
    shapes = [sector.trace(j, count) @ v for j, v in enumerate(updated)]
    return WaveBasis.project(lam, shapes, sector.blade, sector.force, sector.tip), updated
