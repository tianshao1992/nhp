"""2011 能量法的受迫响应部分 / Work balance on a forced orbit, with no aerodynamic input."""

from math import tau

import numpy as np
from scipy.sparse.linalg import spsolve

from examples.shroud.model import ALPHA, BETA, problem
from examples.shroud.response import amplitude, contact, solve
from nhp.forces.analytic.friction import prepare

PAPER = "2011_flutter_energy"


def energy(hb, hz, q):
    # Full structural recovery, using only the HB reaction as data. No assumed energy balance.
    paired = prepare(hb.fn, q.numpy().reshape(-1, 2, 2), hb.config.samples).force
    work = damping = kinetic = 0.0
    for h, (cos, sin) in enumerate(paired[1:], 1):
        sector = hb.model.sectors[h]
        c = ALPHA * sector.mass + BETA * sector.stiffness
        w = tau * hz * h
        external = sector.ports[2].conj() * (hb.model.drive if h == 1 else 0)
        rhs = external - sector.ports[:2].conj().T @ (cos - 1j * sin)
        z = sector.stiffness + 1j * w * c - w * w * sector.mass
        u = spsolve(z, rhs)
        work += 1e6 * np.pi * h * np.vdot(external, 1j * u).real
        damping += 1e6 * np.pi * h * w * np.vdot(u, c @ u).real
        kinetic += 1e6 * 0.25 * w**2 * np.vdot(u, sector.mass @ u).real
    loss = contact(hb, q)["loss_uJ"]
    return dict(
        input_uJ=work,
        structural_uJ=damping,
        friction_uJ=loss,
        relative_defect=abs(work - damping - loss) / work,
        loss_factor=loss / (4 * np.pi * kinetic),
    )


def main():
    from examples.shroud.output import plot, save, table

    rows = []
    fig, (a, b) = plot()
    for hz in (2700, 2800):
        sub = []
        q = None
        for p in np.geomspace(0.03, 9, 32):
            hb = problem(p, h=5, count=48)
            q = solve(hb, hz, q)
            sub.append(dict(Hz=hz, p_N=p, axial_um=amplitude(q) / 2, **energy(hb, hz, q)))
        rows.extend(sub)
        pressure = [r["p_N"] for r in sub]
        a.semilogx(pressure, [r["friction_uJ"] for r in sub], label=f"{hz} Hz")
        b.semilogx(pressure, [r["friction_uJ"] / r["input_uJ"] for r in sub], label=f"{hz} Hz")
    err = max(r["relative_defect"] for r in rows)
    print("Maximum work defect relative to input", err)
    if not err < 1.0e-3:
        raise ArithmeticError("Recheck harmonic and modal truncation")
    a.set(title="Joint dissipation", xlabel="Preload (N)", ylabel="Work per cycle (µJ)")
    b.set(title="Friction share of external work", xlabel="Preload (N)", ylabel="Fraction")
    a.legend()
    b.legend()
    table(PAPER, "energy", rows)
    save(PAPER, "energy", fig)


if __name__ == "__main__":
    main()
