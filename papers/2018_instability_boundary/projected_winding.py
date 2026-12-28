"""稀疏柔度的绕数检查 / Certify a *finite* Hill count against transfer truncation.

Keep the same corrected nonlinear orbit for all comparisons. Control the
operator perturbation over each contour segment, not just at sampled points.
The bounds assume exact arithmetic. A numerical allowance is stated separately.
"""

from math import tau

import numpy as np
from scipy.linalg import eigh

from papers.disk import ALPHA, BETA, FREQUENCIES, factor, geometry, modes

from .bloch import KN, PAPER, normal_modes
from .full_symmetry import F, FullRing, P, balance, differences, narrow_seeds, physical, project
from .mesh_symmetry import Mesh
from .symmetry import study
from .winding import Strip, grouped, orbits, tangent_blocks

# Numerical allowance in μm/N. It does not replace the analytic residual bound.
ROUNDING = 1e-8


class InsufficientBasis(ArithmeticError):
    """The contour test cannot transfer the reduced count to the FE matrices."""


def projection(sector, size, solver="scipy"):
    """Project a fixed-base disk with positive definite K and M, assumed a priori.

    The available modal sample can disprove positivity but cannot certify it.
    """
    K, M = sector.stiffness, sector.mass
    if not (np.all(np.isfinite(sector.values)) and np.all(sector.values > 0)):
        raise ValueError("positive open spectrum required")
    load = sector.ports[1].conj()
    if not 1 <= size <= len(load):
        raise ValueError("invalid projection dimension")
    with factor(M, solver) as solve:
        u = solve(load)
        if not np.linalg.norm(M @ u - load) < 1e-7:
            raise ArithmeticError("mass solve failed")
        mass_gain = np.vdot(load, u).real
        if not 0 < mass_gain < np.inf:
            raise ArithmeticError("invalid mass gain")

    Q = np.empty((len(load), size), dtype=K.dtype)
    with factor(K, solver) as solve:
        rhs = load
        for j in range(size):
            v = solve(rhs)
            raw = np.vdot(v, K @ v).real
            for _ in range(2):
                v = v - Q[:, :j] @ (Q[:, :j].conj().T @ (K @ v))
            norm = np.vdot(v, K @ v).real
            if not norm > 1e-24 * raw:
                raise InsufficientBasis("static Krylov breakdown")
            v /= np.sqrt(norm)
            Q[:, j] = v
            rhs = M @ v
        # W* K W ≈ I, W* M W ≈ diag(mu). Keep the defects of both identities.
        mu, V = eigh(Q.conj().T @ (M @ Q), Q.conj().T @ (K @ Q))
        if not np.all(mu > 0):
            raise ArithmeticError("nonpositive projected mass")
        W = Q @ V
        b = W.conj().T @ load
        KW = K @ W
        E = np.column_stack((load - KW @ b, M @ W - KW * mu))
        # No subtraction of nearly equal full and truncated static modal sums.
        U = solve(E)
        denom = np.maximum(np.linalg.norm(E, axis=0), np.finfo(float).tiny)
        defect = np.max(np.linalg.norm(K @ U - E, axis=0) / denom)
        energy = np.sum(E.conj() * U, axis=0).real
        if not (defect < 1e-7 and np.all(energy >= 0)):
            raise ArithmeticError("unresolved static residual norms")
        orth = W.conj().T @ E
        leakage = np.array([np.linalg.norm(orth[:, 0]), np.linalg.norm(orth[:, 1:])])
    return 1 / mu, abs(b) ** 2 / mu, np.sqrt(energy), leakage, mass_gain, defect


class ProjectedStrip(Strip):
    """Control det(I+GJ) by the reduced determinant and a nonsingular homotopy."""

    def __init__(self, data, frequency, order):
        lam, residue, self.energy, self.leakage, mass, defect = [np.array(v) for v in zip(*data)]
        super().__init__(lam, residue, frequency, order)
        if (
            self.energy.shape != (5, lam.shape[1] + 1)
            or self.leakage.shape != (5, 2)
            or mass.shape != (5,)
            or defect.shape != (5,)
            or any(
                not np.isrealobj(x) or not np.all(np.isfinite(x) & (x >= 0))
                for x in (self.energy, self.leakage, mass, defect)
            )
            or np.min(mass) <= 0
            or np.max(defect) >= 1e-7
        ):
            raise ValueError("invalid projection error data")
        self.right = max(self.right, 2 * np.sqrt(KN * 1e6 * mass.max()) / self.w)
        self.static_defect = max(defect)
        self.weights = np.sqrt(lam * residue)
        if not (ALPHA > 0 and BETA > 0 and 0 < ALPHA * BETA < 0.5):
            raise ValueError("the uniform Rayleigh bound requires 0 < alpha beta < 0.5")
        self.minimum = 2 * np.sqrt(ALPHA * BETA * (1 - ALPHA * BETA))
        self.worst = self.combined = self.limiting = 0.0

    def allowance(self, z, radius):
        """Upper bound in μm/N throughout |δz| ≤ radius in the closed right half-plane.

        Strip.transfer has already bounded each projected modal denominator by
        half its current magnitude. Use a tighter center bound when radius = 0.
        """
        s = self.w * (z + self.shift)
        D = self.lam + s * (self.damping + s)
        t = (2 if radius else 1) * self.weights / abs(D)
        norm = np.linalg.norm(t, axis=-1)
        r = self.w * radius
        c = ((abs(s) + r) * (abs(s + ALPHA) + r))[..., 0]
        residual = self.energy[:, 0] + c * np.sum(self.energy[:, 1:] * t, axis=-1)
        leakage = norm * self.leakage[:, 0] + c * self.leakage[:, 1] * norm**2
        return grouped(1e6 * (residual**2 / self.minimum + leakage)) + ROUNDING

    def check(self, direct):
        """Compare z=0 at all positive harmonics. This spot check alone cannot certify a strip."""
        g = self.transfer(0, False)[0]
        block = g[:, -4 * (self.order + 1) :]
        error = abs(block - direct)
        if not np.all(error <= self.allowance(0, 0)[:, -block.shape[1] :]):
            raise ArithmeticError("direct FE discrepancy exceeds the residual allowance")
        return error.max()

    def step(self, z, J, limit):
        if limit is None:
            return super().step(z, J, None)
        sign, radius, rate, rows = self._interval(z, J, limit)
        # ||diag(δG) J A_r^{-1}||₂ ≤ ||·||_F. Combine with the reduced change
        # bound, which uses the nuclear norm to exclude argument wrapping.
        error = np.max(np.linalg.norm(self.allowance(z, radius) * rows, axis=1))
        if error > self.worst:
            self.worst, self.limiting = error, z
        if not error < 0.9:
            raise InsufficientBasis("insufficient transfer margin")
        if rate:
            radius = min(radius, (0.95 - error) / rate)
        if not 1e-13 < radius < np.inf:
            raise ArithmeticError("unresolved contour step")
        self.combined = max(self.combined, error + rate * radius)
        return sign, radius

    def trace(self, J, limit=0.9):
        self.worst = self.combined = self.limiting = 0.0
        return super().trace(J, limit)


class ModalStrip(Strip):
    """Unverified baseline. A constant static offset adds no contour derivative."""

    def __init__(self, sectors, frequency, order, size, corrected):
        lam = np.array([s.values[:size] for s in sectors])
        weights = np.array([abs(s.shapes[1, :size]) ** 2 for s in sectors])
        super().__init__(lam, weights, frequency, order)
        self.tail = 0
        if corrected:
            exact = np.array([s.static[1, 1].real for s in sectors])
            delta = exact - 1e6 * np.sum(weights / lam, axis=1)
            if KN * max(abs(delta)) >= 0.75:
                raise ArithmeticError("right edge needs a larger bound")
            self.tail = grouped(np.tile(delta, (2 * order + 1, 1)))

    def transfer(self, z, bounded):
        G, r, gamma = super().transfer(z, bounded)
        return G + self.tail, r, gamma


def baseline(sectors, f, h, J):
    """Compare four truncations on an identical orbit."""
    rows = {}
    for size in (1, 8):
        for corrected in (False, True):
            model = ModalStrip(sectors, f, h, size, corrected)
            raw = model.trace(J)
            rows[("static" if corrected else "modal") + str(size)] = raw["even"] + raw["odd"]
    return rows


def refined(split, h, solver):
    """Rebuild the eight-order orbit with direct sparse matrices on a refined mesh."""
    mesh = Mesh(split, solver)
    for k in (1, 3):
        mesh.sectors[k] = modes(k, split=split, solver=solver)
    f = mesh.open + F - FREQUENCIES[1]
    gains = np.zeros((h + 1, 8), complex)
    for j in range(h + 1):
        for k in range(5):
            g = mesh.gain(k, tau * f * j, True)
            gains[j, k] = g[0]
            if j == 1 and k == 4:
                drive = g[1]
    gains[:, 5:] = gains[:, 3:0:-1]
    G, free = physical(gains, drive)
    ring, targets, _ = study(normal_modes(8, split=split, solver=solver), f)
    cases = []
    for name, target in targets.items():
        x, r = balance(G, free, P, project(ring, *target, h, P))
        if not np.max(abs(x + np.einsum("hij,hj->hi", G, r) - free)) < 2e-10:
            raise ArithmeticError("refined HBM orbit rejected")
        diff = differences(x)
        groups = (diff["even_um"] > 1e-6, diff["odd_um"] > 1e-6)
        if groups != (name != "alternating", name == "both"):
            raise ArithmeticError("refined HBM correction changed the symmetry branch")
        cases.append((name, P, x))
    return [mesh.sectors[k] for k in range(5)], f, grouped(gains), cases


def original(h):
    full = FullRing(F, h)
    families = normal_modes(8)
    ring, targets, _ = study(families)
    seeds = {name: project(ring, *target, h, P) for name, target in targets.items()}
    near = narrow_seeds(families, ring, h)
    cases = list(orbits(full, seeds, near, h))
    direct = (1e6 * full.gains).reshape(-1, 4, 2).transpose(2, 0, 1).reshape(2, -1)
    return full.sectors[:5], F, direct, cases


def evaluate(split, h, sizes, solver):
    if split == 1:
        sectors, f, direct, cases = original(h)
    else:
        sectors, f, direct, cases = refined(split, h, solver)
    strips = {}
    for size in sizes:
        data = [projection(s, size, solver) for s in sectors]
        model = ProjectedStrip(data, f, h)
        strips[size] = model, model.check(direct)
    for name, p, x in cases:
        J = tangent_blocks(x, p)
        reference = baseline(sectors, f, h, J) if h == 7 else {}
        for size, (model, error) in strips.items():
            try:
                info = model.trace(J)
                status = "accepted"
            except InsufficientBasis:
                info = dict(even=None, odd=None, max_phase=None, points=None)
                status = "unresolved"
            yield dict(
                split=split,
                H=h,
                Hz=f,
                pattern=name,
                p_N=p,
                size=size,
                status=status,
                **info,
                margin_term=model.worst,
                limiting_real=model.limiting.real,
                limiting_imag=model.limiting.imag,
                combined=model.combined if status == "accepted" else None,
                static_defect=model.static_defect,
                transfer_error_um_N=error,
                **{k: reference.get(k) for k in ("modal1", "static1", "modal8", "static8")},
            )


def main():
    import argparse

    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--order", type=int, nargs="+", choices=(7, 15, 31), default=(7,))
    parser.add_argument("--size", type=int, nargs="+", default=(8, 24))
    args = parser.parse_args()
    rows = []
    for h in args.order:
        for row in evaluate(args.split, h, args.size, args.solver):
            print(
                args.split,
                h,
                row["pattern"],
                row["p_N"],
                row["size"],
                row["status"],
                row["even"],
                row["odd"],
                flush=True,
            )
            rows.append(row)
            table(PAPER, f"projected_winding_s{args.split}", rows)
    modes.cache_clear()
    geometry.cache_clear()


if __name__ == "__main__":
    main()
