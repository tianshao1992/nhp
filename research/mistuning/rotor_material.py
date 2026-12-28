"""Rotor 67 叶片弹性模量 / Vary E at fixed geometry, speed and mass."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh

from papers.disk import factor
from research.full_annulus import td45
from research.mistuning import (
    material_tangent,
    rotor67,
    rotor_steady,
    rotor_transfer,
    spin_batch,
    td45_quadrature,
)

SPEED = 1680.0
THERMAL = 28 * 1.2e-5


@dataclass
class Assembly:
    """Only blade E varies. The disk and boundary conditions remain unchanged."""

    blade: spin_batch.Tangent
    disk: spin_batch.Tangent
    relative: float = 0.0

    @property
    def x(self):
        return self.blade.x

    def __call__(self, u, thermal=0.0):
        if not (-1 < self.relative < np.inf):
            raise ValueError("Expected positive blade Young's modulus")
        kb, fb = self.blade(u, thermal)
        kd, fd = self.disk(u, thermal)
        return kd + (1 + self.relative) * kb, fd + (1 + self.relative) * fb


def inputs(path, solver):
    """Tuned equilibrium and disjoint material groups for the 2025 R1 archive."""
    sector, d, state = rotor_steady.operating_point(path, solver=solver, return_state=True)
    x, cells, *_ = rotor67.inputs(path)
    kwargs = dict(young=220e9, poisson=0.3, law="log", quadrature=td45_quadrature.auto_groups)
    groups = Assembly(
        *(spin_batch.Tangent(x, group, **kwargs) for group in (cells[:1140], cells[1140:]))
    )
    mb = td45_quadrature.mass(x, cells[:1140], density=7840)
    return sector, d, state.displacement, groups, mb


def spin_load(mass):
    """Centrifugal load tangent in the global X,Y plane."""
    return SPEED**2 * mass @ sparse.diags(np.tile([1.0, 1.0, 0.0], mass.shape[0] // 3))


def jacobian(groups, u, mass):
    """Actual static derivative. Do not substitute it for the vibration model."""
    blade = material_tangent.Derivative(groups.blade, u, THERMAL)
    disk = material_tangent.Derivative(groups.disk, u, THERMAL)
    spin = spin_load(mass)
    return lambda du: blade(du) + disk(du) - spin @ du


def residual(sector, groups, spin, u, delta):
    """u[physical DOF, sector] in local xyz. Apply root and cyclic forces by virtual work."""
    u, delta = np.asarray(u), np.asarray(delta)
    if (
        delta.ndim != 1
        or not len(delta)
        or u.shape != (groups.x.size, len(delta))
        or np.iscomplexobj(u)
        or np.iscomplexobj(delta)
        or not np.isfinite(u).all()
        or not np.isfinite(delta).all()
        or np.any(delta <= -1)
    ):
        raise ValueError("Expected one positive material multiplier and real state per sector")
    f = -spin @ (groups.x.ravel()[:, None] + u)
    for j, e in enumerate(delta):
        local = u[:, j].reshape(groups.x.shape)
        f[:, j] += (1 + e) * material_tangent.force(groups.blade, local, THERMAL)
        f[:, j] += material_tangent.force(groups.disk, local, THERMAL)
    return sector.assemble(f)


def impulse_response(sector, groups, u0, count, solver="scipy", *, inverse=None):
    """Free-coordinate derivative [m] for one unit relative change of blade 1.

    Save this array once. Other blade locations differ only by a cyclic shift.
    """
    if not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError("Expected at least two sectors")
    jac = jacobian(groups, u0, sector.m)
    impulse = np.zeros((u0.size, count))
    impulse[:, 0] = -material_tangent.force(groups.blade, u0, THERMAL)
    return material_tangent.correction(
        sector, sector.assemble(impulse), jac, solver, inverse=inverse
    )


def equilibrate(sector, groups, delta, initial, apply, *, scale=None, tol=1e-7, limit=14):
    """Reuse one tuned inverse. Check the nonlinear equilibrium of this specific pattern."""
    u = initial.copy()
    spin = spin_load(sector.m)
    remaining = residual(sector, groups, spin, u, delta)
    start_norm = np.linalg.norm(remaining)
    if scale is None:
        scale = start_norm or 1.0
    if not (0 < scale < np.inf and 0 < tol < 1 and isinstance(limit, int) and limit >= 1):
        raise ValueError("Expected a finite nonzero load scale and a positive iteration budget")
    if start_norm <= tol * scale:
        return u
    for i in range(1, limit + 1):
        start = clock()
        u -= sector.expand(apply(remaining))
        remaining = residual(sector, groups, spin, u, delta)
        error = np.linalg.norm(remaining) / scale
        print("Static update, residual, seconds", i, error, clock() - start, flush=True)
        if error <= tol:
            return u
        if not np.isfinite(error) or error >= 1e2:
            break
    raise ArithmeticError(f"Unresolved static update {i}: {error}")


def first_mode(stiffness, mass, trace, solver):
    """First mode on one fixed travelling-wave subspace, normalized to unit mass."""
    k, m = (trace.conj().T @ a @ trace for a in (stiffness, mass))
    with factor(k, solver) as solve:
        inv = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
        lam, v = eigsh(
            k,
            2,
            M=m,
            sigma=0.0,
            OPinv=inv,
            v0=np.random.default_rng(15).normal(size=k.shape[0]),
            tol=1e-10,
        )
    order = np.argsort(lam)
    w2 = lam[order[0]]
    if w2 <= 0 or lam[order[1]] < (1 + 1e-6) * w2:
        raise ArithmeticError("Expected an isolated positive EO2 mode")
    q = v[:, order[0]]
    residual = np.linalg.norm(k @ q - w2 * (m @ q)) / np.linalg.norm(k @ q)
    if not residual < 1e-7:
        raise ArithmeticError(f"Unresolved EO2 mode: {residual}")
    psi = trace @ q
    psi /= np.sqrt(np.vdot(psi, mass @ psi).real)
    return np.sqrt(w2) / (2 * np.pi), psi, residual


def slope(hz, psi, dk):
    """∂f/∂e [Hz per unit relative change], fixed mass and isolated mode."""
    return np.vdot(psi, dk @ psi).real / (8 * np.pi**2 * hz)


def uniform(path=td45.DEFAULT, solver="scipy"):
    """Compare frozen nominal K, fixed-state material K and re-equilibrated E."""
    sector, d, u, groups, mb = inputs(path, solver)
    trace = sector.trace(2, len(d))
    nominal = rotor_transfer.blade_perturbation(sector.blade, mb, SPEED)
    hz, v, res = first_mode(sector.k, sector.m, trace, solver)
    print("Tuned EO2 [Hz], residual", hz, res, flush=True)
    for name, dk in (("nominal", nominal), ("material", sector.blade)):
        print(name, "Hz per 1%", 0.01 * slope(hz, v, dk))
    fb = material_tangent.force(groups.blade, u, THERMAL)
    t = sector.t0 + sector.t1
    rhs = -(t.T @ fb)[:, None]
    du, history = material_tangent.correction(sector, rhs, jacobian(groups, u, sector.m), solver)
    direction = (t @ du).reshape(u.shape)
    print("Static derivative residuals", history, flush=True)
    for h in (1e-3, 1e-4):
        plus = Assembly(groups.blade, groups.disk, h)(u + h * direction, THERMAL)[0]
        minus = Assembly(groups.blade, groups.disk, -h)(u - h * direction, THERMAL)[0]
        print("Rebalanced Hz per 1%", h, 0.01 * slope(hz, v, (plus - minus) / (2 * h)), flush=True)
    for step in (0.01, 0.03):
        pairs = []
        for e in (-step, step):
            # Start over from zero. Do not use the sensitivity as a predictor here.
            state = spin_batch.equilibrium(
                Assembly(groups.blade, groups.disk, e),
                sector.m,
                t,
                speed=SPEED,
                thermal=THERMAL,
                steps=2,
                solver=solver,
                tol=1e-10,
            )
            matrices = (sector.k + e * nominal, sector.k + e * sector.blade, state.stiffness)
            modes = [first_mode(k, sector.m, trace, solver) for k in matrices]
            mac = min(abs(np.vdot(v, sector.m @ q)) ** 2 for _, q, _ in modes)
            if not mac > 0.95:
                raise ArithmeticError("Check mode identity under material changes")
            pairs.append([f for f, _, _ in modes])
            rel = np.linalg.norm(state.displacement - u - e * direction) / np.linalg.norm(
                state.displacement - u
            )
            print("e, nominal / material / rebalanced Hz", e, pairs[-1])
            print(
                "min MAC, max modal residual, static residual, displacement error",
                mac,
                max(r for _, _, r in modes),
                state.history[-1][-1],
                rel,
                flush=True,
            )
        print(
            "Central slopes Hz per 1%",
            0.01 * (np.array(pairs[1]) - pairs[0]) / (2 * step),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=td45.DEFAULT)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    args = parser.parse_args()
    uniform(args.file, args.solver)
