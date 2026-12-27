"""网格加密与横向 +1 穿越 / Sparse H8 validation without a dense eigenspectrum.

Use orders 0, 4 for the alternating orbit and order 2 for its transverse
perturbation. The static-corrected 48-mode transfer predicts roots only.
"""

from dataclasses import dataclass
from math import tau

import numpy as np
import torch
from scipy.optimize import brentq

from nhp.continuation import ArcLengthSolver, refine_turn
from nhp.forces import Gap
from papers.disk import ALPHA, BETA, FREQUENCIES, factor, geometry, modes

from .bloch import KN, PAPER
from .full_symmetry import F, P, balance, differences, hill, physical, tangent
from .symmetry_arcs import LocalBranch, apply, blocks, contact_state, pack, unpack


@dataclass
class Orbit:
    base: np.ndarray
    free: np.ndarray
    transverse: np.ndarray

    def solution(self, pressure=P):
        x, r = balance(self.base[:, None, None], self.free[:, None], pressure, self.free[:, None])
        error = np.max(abs(x[:, 0] + self.base * r[:, 0] - self.free))
        if error > 2e-10:
            raise ArithmeticError("alternating equilibrium")
        return x[:, 0], tangent(x[:, 0], pressure)

    def matrix(self, pressure=P):
        return hill(self.transverse, self.solution(pressure)[1])


class Mesh:
    """Only three spatial orders. A direct solve verifies every retained load column."""

    def __init__(self, split, solver="scipy"):
        self.solver, self.split = solver, split
        self.sectors = {k: modes(k, split=split, solver=solver) for k in (0, 2, 4)}
        s = self.sectors[4]
        normal = abs(s.shapes[1]) > abs(s.shapes[0])
        self.open = np.sqrt(s.values[normal][0]) / tau
        self.dofs = s.mass.shape[0]
        self.residual, self.factors = 0.0, 0

    def solve(self, Z, load):
        with factor(Z, self.solver) as solve:
            U = solve(load)
        self.factors += 1
        error = np.max(np.linalg.norm(Z @ U - load, axis=0))
        if not error < 1e-7:
            raise ArithmeticError("sparse sector equilibrium")
        self.residual = max(self.residual, error)
        return U

    def gain(self, k, w, direct, *, derivative=False):
        """Return G and optionally dG/dw. The adjoint for a complex shift uses Zᵀ."""
        sector = self.sectors[k]
        B = sector.ports[1:]
        if direct:
            Z = sector.dynamic(w)
            U = self.solve(Z, B.conj().T)
            g = 1e6 * (B[0] @ U)
            if not derivative:
                return g
            v = U[:, 0] if k in (0, 4) else self.solve(Z.T, B[0])
            dZU = (1j * ALPHA - 2 * w) * (sector.mass @ U) + 1j * BETA * (sector.stiffness @ U)
            return g, -1e6 * (v @ dZU)
        phi = sector.shapes[1:]
        lam = sector.values
        dynamic = lam - w * w + 1j * w * (ALPHA + BETA * lam)
        tail = 1 / dynamic - 1 / lam
        g = sector.static[1, 1:] + 1e6 * ((phi[0] * tail) @ phi.conj().T)
        if not derivative:
            return g
        derivative = (2 * w - 1j * (ALPHA + BETA * lam)) / dynamic**2
        return g, 1e6 * ((phi[0] * derivative) @ phi.conj().T)

    def transverse(self, f, h, sigma, direct):
        return np.array([self.gain(2, tau * f * (j - 1j * sigma), direct)[0] for j in range(h + 1)])

    def orbit(self, f, h, direct=False):
        base = [self.gain(4 * (j % 2), tau * f * j, direct) for j in range(h + 1)]
        free = np.zeros(h + 1, complex)
        free[1] = base[1][1]
        gains = np.array(base)[:, 0]
        gains[0] = gains[0].real
        return Orbit(gains, free, self.transverse(f, h, 0, direct))


def crossing(matrix, bracket):
    """Use a cheap derivative to start the secant iteration on *direct* determinants."""
    estimate = brentq(lambda x: np.linalg.det(matrix(x, False)), *bracket)
    step = 1e-4 * (bracket[1] - bracket[0])

    def det(a):
        return np.linalg.det(matrix(a, False))

    slope = (det(estimate + step) - det(estimate - step)) / (2 * step)
    value = estimate
    previous = old = None
    for count in range(1, 7):
        A = matrix(value, True)
        residual = np.linalg.det(A)
        if previous is not None:
            slope = (residual - old) / (value - previous)
        if not 1e-12 < abs(slope) < np.inf:
            raise ArithmeticError("unresolved transverse slope")
        if abs(residual) < 1e-10 and abs(residual / slope) < 1e-8 * (bracket[1] - bracket[0]):
            small = np.linalg.svd(A, compute_uv=False)
            if not (small[-1] < 1e-8 and small[-2] > 1e-5):
                raise ArithmeticError("non-simple transverse block")
            return dict(
                value=value,
                estimate=estimate,
                singular=small[-1],
                second=small[-2],
                direct=count,
                slope=slope,
            )
        previous, old = value, residual
        value -= residual / slope
        if not bracket[0] <= value <= bracket[1]:
            raise ArithmeticError("left the predicted bracket")
    raise ArithmeticError("direct crossing correction failed")


def study(mesh, h):
    """Fixed physical frequency and fixed EO4 detuning are distinct comparisons."""
    f = mesh.open + F - FREQUENCIES[1]
    shifted = mesh.orbit(f, h, True)
    fixed = mesh.orbit(F, h, True) if mesh.split != 1 else shifted
    predicted = mesh.orbit(f, h)
    J = shifted.solution()[1]

    def pressure(p, direct):
        return (shifted if direct else predicted).matrix(p)

    def frequency(hz, direct):
        return mesh.orbit(hz, h, direct).matrix()

    def exponent(sigma, direct):
        return hill(mesh.transverse(f, h, sigma, direct), J)

    key = dict(
        split=mesh.split,
        dofs_sector=mesh.dofs,
        H=h,
        open_Hz=mesh.open,
        shifted_Hz=f,
        fixed_det=np.linalg.det(fixed.matrix()),
        shifted_det=np.linalg.det(shifted.matrix()),
    )
    for name, fun, bracket in (
        ("lower_N", pressure, (0.05, P)),
        ("upper_N", pressure, (P, 0.25)),
        ("growth", exponent, (0.0, 0.025)),
        ("lower_Hz", frequency, (f - 35.0, f)),
        ("upper_Hz", frequency, (f, f + 40.0)),
    ):
        row = crossing(fun, bracket)
        multiplier = np.exp(tau * row["value"]) if name == "growth" else 1.0
        yield dict(
            **key,
            kind=name,
            **row,
            multiplier=multiplier,
            cumulative_factors=mesh.factors,
            max_residual_N=mesh.residual,
        )


class EvenBranch(LocalBranch):
    """四扇区重复 / Keep all even spatial orders. Omit odd *perturbations* here."""

    def __init__(self, mesh, h, direct):
        self.mesh, self.h, self.direct = mesh, h, direct
        self.gap = Gap(tuple(range(8)), -P / KN, KN, integration="event")
        self.size, self.f = 16 * (h + 1), None

    def update(self, f):
        gains = np.zeros((self.h + 1, 8), complex)
        slopes = np.zeros_like(gains)
        for j in range(self.h + 1):
            for k in (0, 2, 4):
                z, dz = self.mesh.gain(k, tau * f * j, self.direct, derivative=True)
                gains[j, k], slopes[j, k] = z[0], tau * j * dz[0]
                if k == 4 and j == 1:
                    drive, slope = z[1], tau * dz[1]
        gains[:, 6], slopes[:, 6] = gains[:, 2], slopes[:, 2]
        G, g = physical(gains, drive)
        dG, dg = physical(slopes, slope)
        self.A, self.g = blocks(G), pack(g)
        self.dA, self.dg = blocks(dG), pack(dg)
        self.f = f
        return G, g

    def equilibrium(self, q, f, jacobian, *, frequency=True):
        if not self.direct and f.item() != self.f:
            self.update(f.item())
        return super().equilibrium(q, f, jacobian, frequency=frequency)


def predicted_turns(mesh, h):
    """Follow the single-split branch from its upper +1 crossing using modal prediction."""
    center = mesh.open + F - FREQUENCIES[1]
    high = brentq(lambda f: np.linalg.det(mesh.orbit(f, h).matrix()), center, center + 40)
    v = np.linalg.svd(mesh.orbit(high, h).matrix())[2][-1]
    mode = v[::2] - 1j * v[1::2]
    mode[0] = mode[0].real
    direction = mode[:, None] * np.tile([1, 0, -1, 0], 2)
    f = high - 0.1
    alternating = mesh.orbit(f, h).solution()[0][:, None] * (-1) ** np.outer(
        np.arange(h + 1), np.arange(8)
    )
    branch = EvenBranch(mesh, h, False)
    G, g = branch.update(f)
    x, _ = balance(G, g, P, alternating + 0.3 * np.sqrt(0.1) * direction)
    if differences(x)["even_um"] < 0.01:
        raise ArithmeticError("split predictor merged")
    arc = ArcLengthSolver(branch, 0.16, direction=-1, max_err=1e-10)
    q, f = branch.coefficients(pack(x)), branch.scalar(f)
    previous = None
    last = None
    found = 0
    for _ in range(360):
        f, q = arc.solve_w_X(f, q)
        z = torch.cat((q, f.reshape(1, 1)), dim=1)
        slope = arc.last_tangent[0, -1].item()
        if previous is not None and slope * last < 0:
            yield refine_turn(branch.equations, previous, z, tol=1e-10)
            found += 1
            if found == 2:
                return
        previous, last = z, slope
    raise ArithmeticError("missing one or both predicted turns")


def direct_turn(mesh, h, z, t):
    """Refresh the sparse FE tangent and verify the simple fold in the selected subspace."""
    estimate = z[0, -1].item()
    branch = EvenBranch(mesh, h, True)
    for iteration in range(1, 5):
        f = z[0, -1].item()
        branch.update(f)
        R, J = branch.equations(z, True)
        u, s, v = np.linalg.svd(J[0, :, :-1].numpy())
        residual = np.max(abs(R[0].numpy()))
        if residual < 1e-9 and s[-1] < 1e-8:
            break
        z, t = refine_turn(branch.equations, z - 0.025 * t, z + 0.025 * t, tol=1e-10)
    else:
        raise ArithmeticError("sparse fold correction failed")
    q = z[0, :-1].numpy()
    x = unpack(q)
    state = contact_state(x)
    split = differences(x)
    if split["even_um"] < 0.01 or split["odd_um"] > 1e-6 or np.max(abs(x[:, :4] - x[:, 4:])) > 1e-6:
        raise ArithmeticError("lost the single-split branch")
    d2 = branch.projection(q).directional(np.r_[v[-1], 0.0, 0.0])[:, : len(q)] @ v[-1]
    transverse = u[:, -1] @ J[0, :, -1].numpy()
    quadratic = u[:, -1] @ apply(branch.A, d2)
    if not (s[-2] > 1e-5 and abs(transverse) > 1e-6 and abs(quadratic) > 1e-6):
        raise ArithmeticError("degenerate fold")
    return dict(
        split=mesh.split,
        H=h,
        Hz=f,
        estimate_Hz=estimate,
        direct=iteration,
        curvature=-quadratic / transverse,
        singular=s[-1],
        second=s[-2],
        residual_um=residual,
        max_residual_N=mesh.residual,
        **split,
        **state,
    )


def main():
    import argparse

    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--split", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2))
    parser.add_argument("--order", nargs="+", type=int, choices=(3, 7), default=(3, 7))
    parser.add_argument("--folds", action="store_true", help="run only the two frequency folds")
    args = parser.parse_args()
    rows = []
    for split in args.split:
        mesh = Mesh(split, args.solver)
        for h in args.order:
            if args.folds:
                for z, t in predicted_turns(mesh, h):
                    row = direct_turn(mesh, h, z, t)
                    print(split, h, "fold", row["Hz"], row["curvature"], flush=True)
                    rows.append(row)
                    table(PAPER, "full_symmetry_mesh_turns", rows)
                continue
            for row in study(mesh, h):
                print(split, h, row["kind"], row["value"], row["direct"], flush=True)
                rows.append(row)
                table(PAPER, "full_symmetry_mesh", rows)
        del mesh
        modes.cache_clear()
        geometry.cache_clear()


if __name__ == "__main__":
    main()
