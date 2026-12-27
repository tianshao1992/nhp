"""全环增长指数计数 / Argument principle for a finite two-sided Hill expansion.

Dense complete modes are affordable here on the original H8 mesh only.
Integrate the change in argument on the boundary of one Floquet strip.
The step bound controls phase wrapping, not harmonic or roundoff error.
"""

from dataclasses import dataclass
from math import pi, tau

import numpy as np
from scipy.linalg import eigh

from nhp.forces.events import find_crossings
from papers.disk import ALPHA, BETA

from .bloch import KN, PAPER, normal_modes
from .full_symmetry import (
    F,
    FullRing,
    P,
    alternating,
    balance,
    differences,
    narrow_seeds,
    pressure_edges,
    project,
)
from .symmetry import study


def spectral_data(full):
    """All normal residues, including modes dominated by other directions."""
    poles, residues = [], []
    for sector in full.sectors[:5]:
        _, U = eigh(
            sector.stiffness.toarray(),
            sector.mass.toarray(),
            driver="gvd",
            overwrite_a=True,
            overwrite_b=True,
        )
        # Recompute Rayleigh quotients after diagonalizing the broad spectrum.
        mass = np.einsum("ij,ij->j", U.conj(), sector.mass @ U).real
        energy = np.einsum("ij,ij->j", U.conj(), sector.stiffness @ U).real
        poles.append(energy / mass)
        residues.append(abs(sector.ports[1] @ U) ** 2 / mass)
    return np.array(poles), np.array(residues)


def tangent_blocks(x, p):
    """J_hk,lr uses the (h−l,k−r) coefficient of k_n times the contact indicator."""
    H = len(x) - 1
    if x.shape[1] != 8 or np.max(abs(x[:, :4] - x[:, 4:])) > 1e-8:
        raise ValueError("four-sector repetition required for the two parity blocks")
    d = np.arange(-2 * H, 2 * H + 1)
    coeff = np.zeros((len(d), 8), complex)
    for j, channel in enumerate(x.T):
        pairs = np.stack((channel.real, -channel.imag), axis=1)
        pairs[0, 0] += p / KN
        cuts, _, closed = find_crossings(pairs)
        for a, b in zip(cuts[:-1][closed], cuts[1:][closed]):
            width = (b - a) / tau
            coeff[:, j] += KN * width * np.exp(-0.5j * (a + b) * d) * np.sinc(width * d)
    t = np.fft.ifft(coeff, axis=1)
    if np.max(abs(t[:, 1::2])) > 1e-9:
        raise ArithmeticError("contact intervals couple the parity blocks")
    h = np.repeat(np.arange(-H, H + 1), 4)
    k = np.tile(np.arange(0, 8, 2), 2 * H + 1)
    block = t[h[:, None] - h + 2 * H, k[:, None] - k]
    return block


def grouped(g):
    """同奇偶波数组 / Rearrange (h,k) by parity, with k=5,6,7 obtained by reciprocity."""
    return g[:, [0, 1, 2, 3, 4, 3, 2, 1]].reshape(-1, 4, 2).transpose(2, 0, 1).reshape(2, -1)


@dataclass
class Strip:
    """Open Rayleigh modes give no poles for Re(z) ≥ 0, where λ = exp(2πz)."""

    lam: np.ndarray
    residue: np.ndarray
    frequency: float
    order: int

    def __post_init__(self):
        if (
            self.lam.ndim != 2
            or self.lam.shape[0] != 5
            or self.residue.shape != self.lam.shape
            or not np.isrealobj(self.lam)
            or not np.isrealobj(self.residue)
            or not np.all(np.isfinite(self.lam))
            or not np.all(np.isfinite(self.residue))
            or not np.all(self.lam > 0)
            or not np.all(self.residue >= 0)
            or not self.residue.any()
            or not 0 < self.frequency < np.inf
            or type(self.order) is not int
            or self.order < 0
        ):
            raise ValueError("positive open frequencies and nonnegative residues required")
        self.w = tau * self.frequency
        self.shift = 1j * np.arange(-self.order, self.order + 1)[:, None, None]
        self.damping = ALPHA + BETA * self.lam
        self.right = 2 * np.sqrt(KN * 1e6 * self.residue.sum(axis=1).max()) / self.w

    def transfer(self, z, bounded):
        """Bound |δG_i| ≤ γ_i |δz| within a disk that avoids all open-system poles."""
        s = self.w * (z + self.shift)
        D = self.lam + s * (self.damping + s)
        g = grouped(1e6 * np.sum(self.residue / D, axis=-1))
        if not bounded:
            return g, None, None
        b = abs(2 * s + self.damping)
        d = abs(D)
        # r (b + r) ≤ |D|/2 gives |D(s+δs)| ≥ |D|/2 for |δs| ≤ r.
        r = np.min(d / (b + np.sqrt(b * b + 2 * d)))
        gamma = 2e6 * self.w * np.sum(self.residue * (b + r) / d**2, axis=-1)
        return g, r / self.w, grouped(gamma)

    def check(self, full):
        g = self.transfer(0, False)[0]
        direct = (
            (1e6 * full.gains[: self.order + 1]).reshape(-1, 4, 2).transpose(2, 0, 1).reshape(2, -1)
        )
        error = np.max(abs(g[:, -direct.shape[1] :] - direct))
        if not error < 1e-7:
            raise ArithmeticError("complete-mode and direct FE transfer disagree")
        return error

    def _interval(self, z, J, limit):
        """Control the nuclear norm of δA A⁻¹ by a sum of row norms."""
        g, radius, gamma = self.transfer(z, limit is not None)
        A = np.eye(len(J)) + g[:, :, None] * J
        sign = np.linalg.slogdet(A)[0]
        if not np.all(abs(sign) > 0):
            raise ArithmeticError("singular contour")
        if limit is None:
            return sign, None, None, None
        # Solve for (J A⁻¹)ᵀ. The same contact block acts on both spatial parities.
        rows = np.linalg.solve(A.transpose(0, 2, 1), np.broadcast_to(J.T, A.shape))
        norms = np.linalg.norm(rows, axis=1)
        rate = np.max(np.sum(gamma * norms, axis=1))
        if not np.isfinite(rate) or np.any(gamma < 0):
            raise ArithmeticError("invalid contour variation")
        if rate:
            radius = min(radius, limit / rate)
        if not (1e-13 < radius < np.inf):
            raise ArithmeticError("near-singular contour or stalled step")
        return sign, radius, rate, norms

    def step(self, z, J, limit):
        return self._interval(z, J, limit)[:2]

    def trace(self, J, limit=0.9):
        """Upper half of the boundary, for a real orbit with conjugate Fourier pairs.

        The right edge uses the norm bound for projected positive contact stiffness.
        It is invalid for an arbitrary tangent, even if the phase samples look smooth.
        """
        if not 0 < limit < 1:
            raise ValueError("step limit must be between zero and one")
        n = 4 * (2 * self.order + 1)
        if (
            J.shape != (n, n)
            or not np.isfinite(J).all()
            or not np.allclose(J, J.conj().T, atol=1e-11, rtol=0)
        ):
            raise ValueError("Expected a finite Hermitian contact block")
        bounds = np.linalg.eigvalsh(J)
        if bounds[0] < -1e-10 or bounds[-1] > KN + 1e-10:
            raise ValueError("Projected contact stiffness must lie between zero and kn")
        # Reflect (h, k) to (−h, −k) in both wave-number groups.
        indices = np.arange(n).reshape(-1, 4)[::-1]
        for parity, columns in enumerate(([0, 3, 2, 1], [3, 2, 1, 0])):
            if not self.residue[parity::2].any():
                continue  # G ≡ 0 for the entire group, so its determinant is identically one.
            reverse = indices[:, columns].ravel()
            if not np.allclose(J[np.ix_(reverse, reverse)], J.conj(), rtol=0, atol=1e-11):
                raise ValueError("half-contour requires conjugate symmetry")
        z = self.right
        signs = []
        for target in (self.right + 0.5j, 0.5j, 0j):
            while z != target:
                sign, radius = self.step(z, J, limit)
                signs.append(sign)
                if len(signs) > 10000:
                    raise ArithmeticError("contour budget exceeded")
                delta = target - z
                z = target if abs(delta) <= radius else z + radius * delta / abs(delta)
        signs.append(self.step(0, J, limit)[0])
        counts, change = phase_counts(signs)
        if min(counts) < 0 or change >= pi / 2:
            raise ArithmeticError("unresolved argument variation")
        return dict(even=counts[0], odd=counts[1], max_phase=change, points=len(signs))

    def coarse(self, J):
        """Fixed 104 intervals for comparison only. Negative counts reveal aliasing."""
        top = np.geomspace(1e-3, self.right + 1e-3, 33) - 1e-3
        z = np.r_[
            self.right + 1j * np.linspace(0, 0.5, 9),
            top[::-1][1:] + 0.5j,
            0.5j * np.linspace(1, 0, 65)[1:] ** 2,
        ]
        return phase_counts([self.step(t, J, None)[0] for t in z])


def phase_counts(signs):
    a = np.asarray(signs)
    phases = np.angle(a[1:] * a[:-1].conj())
    turns = phases.sum(axis=0) / pi
    if not np.all(abs(turns - np.rint(turns)) < 1e-7):
        raise ArithmeticError("inconsistent half-contour endpoints")
    return np.rint(turns).astype(int), np.max(abs(phases))


def orbits(full, seeds, near, order):
    n = order + 1
    for name, seed in seeds.items():
        x, r = balance(full.G, full.free, P, seed[:n])
        full.recover(x, r)
        yield name, P, x
    base = seeds["alternating"][:n]
    p = list(pressure_edges(full, base))[-1]["p_N"] + 1e-5
    _, x, r = alternating(full, p, base)
    full.recover(x, r)
    yield "alternating", p, x
    previous = 0
    for name, seed in near.items():
        x, r = balance(full.G, full.free, p, seed[:n])
        full.recover(x, r)
        difference = differences(x)["even_um"]
        if difference < previous + 0.01:
            raise ArithmeticError("narrow branches merged")
        previous = difference
        yield name, p, x


def main():
    from papers.output import table

    full = FullRing(F, 31)
    data = spectral_data(full)
    families = normal_modes(8)
    ring, targets, _ = study(families)
    seeds = {name: project(ring, *target, 31, P) for name, target in targets.items()}
    near = narrow_seeds(families, ring, 31)
    rows = []
    for order in (7, 15, 31):
        strip = Strip(*data, F, order)
        error = strip.check(full)
        for name, p, x in orbits(full, seeds, near, order):
            J = tangent_blocks(x, p)
            result = strip.trace(J)
            coarse, phase = strip.coarse(J)
            row = dict(
                H=order,
                pattern=name,
                p_N=p,
                **differences(x),
                **result,
                coarse_even=coarse[0],
                coarse_odd=coarse[1],
                coarse_phase=phase,
                transfer_error_um_N=error,
            )
            print(order, name, p, result, flush=True)
            rows.append(row)
            table(PAPER, "full_symmetry_winding", rows)


if __name__ == "__main__":
    main()
