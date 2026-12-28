"""中幅根每周期摩擦功 / Explicit and implicit work sensitivities at fixed frequency."""

import argparse
from dataclasses import replace
from math import pi, tau

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic.jenkins import pairs
from papers.output import table
from papers.shroud import Anchor, Case, field_adjoint, recover, sectors, surface

from . import branch_resolution as resolution
from . import distributed_folds as phase
from .mesh_folds import PAPER, P


def work_weight(z):
    """A q = πh [b,−a] for shear components only, omitting DC. Aᵀ = −A."""
    q = pairs(z.reshape(len(z), -1))
    w = np.zeros_like(q)
    h = pi * np.arange(1, len(z))
    w[:, 1:, 1::2] = h * q[:, 1:, 2::2]
    w[:, 1:, 2::2] = -h * q[:, 1:, 1::2]
    return w


def work_gradient(lin):
    """W = Fᵀ A q. Return partial derivatives at fixed q and at fixed parameters."""
    v = work_weight(lin.orbit.displacement)
    fixed = {k: np.vdot(v, fp) for k, fp in lin.force_partials.items()}
    gradient = (lin.force_jacobian.T @ v.ravel()).reshape(v.shape) - work_weight(lin.reaction)
    return fixed, gradient


def compare(model, initial, frames, solver, step=1e-6):
    """同一根上重求两侧平衡 / Include the orbit change before comparing with differences."""
    hz, law = model.ref, model.law
    orbit, lin = model.balance(hz).newton(initial, tol=5e-12, with_tangent=True)
    q = pairs(orbit.displacement.reshape(len(orbit.displacement), -1))
    case = Case(model.surf, law, orbit)
    fixed, gradient = work_gradient(lin)
    implicit, history = field_adjoint(frames, hz, case, lin, gradient, solver)
    cases = [case]
    rows = []
    for key, unit in (("preload", "uJ/N"), ("mu", "uJ")):
        values, frozen = [], []
        for sign in (-1, 1):
            trial = replace(law, **{key: getattr(law, key) + sign * step})
            bal = replace(model, law=trial).balance(hz)
            frozen.append(bal.orbit(q).work.sum())
            other, _ = bal.newton(orbit.displacement, tol=5e-12, with_tangent=True)
            if (
                np.max(abs(other.displacement - orbit.displacement)) > 1e-3
                or not np.array_equal(other.slipped, orbit.slipped)
                or not np.array_equal(other.opened > 0, orbit.opened > 0)
            ):
                raise ArithmeticError(f"Changed branch or contact set at {key} perturbation")
            cases.append(Case(model.surf, trial, other))
            values.append(other.work.sum())
        central = (values[1] - values[0]) / (2 * step)
        fixed_central = (frozen[1] - frozen[0]) / (2 * step)
        total = fixed[key] + implicit[key]
        if not np.allclose([fixed[key], total], [fixed_central, central], rtol=1e-5, atol=1e-8):
            raise ArithmeticError(f"Inconsistent {key} work derivatives")
        rows.append(
            dict(
                parameter=key,
                unit=unit,
                step=step,
                fixed=fixed[key],
                fixed_central=fixed_central,
                implicit=implicit[key],
                total=total,
                central=central,
            )
        )

    # Always keep the false-stick flag, even when the discrete derivatives agree.
    checks = [data for _, data in recover(frames, hz, cases, solver)]
    common = resolution.diagnose(model, hz, orbit)
    return [
        dict(
            **common,
            **row,
            adjoint_norm=history[-1],
            max_jump_um=max(c["jump_um"] for c in checks),
            max_field_N=max(c["field_bound_N"] for c in checks),
            max_balance_uJ=max(c["balance_uJ"] for c in checks),
        )
        for row in rows
    ]


def study(solver="scipy", *, continuous=False, samples=(16, 32, 64, 128, 256, 512, 1024, 2048)):
    hz, seeds = phase.reference(1, solver)
    frames, area, x = sectors(1)
    base = [frames[h % 2].direct(tau * h * hz, solver) for h in range(8)]
    law = Law(0.22, 0.10, P, 0.30, samples=128)
    anchor = Anchor(surface(x, area, 0), law, base, [f.modes(solver) for f in frames], hz)
    [warm] = resolution.roots(anchor, [seeds[1]])
    laws = [replace(law, samples=n) for n in samples]
    if continuous:
        laws.extend(replace(law, method="continuous", samples=n) for n in (112, 224))
    rows = []
    for trial in laws:
        model = replace(anchor, law=trial)
        pair = compare(model, warm.displacement, frames, solver)
        print(trial.method, trial.samples, [float(row["total"]) for row in pair], flush=True)
        rows.extend(pair)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    table(PAPER, "work_sensitivity", study(args.solver, continuous=args.continuous))


if __name__ == "__main__":
    main()
