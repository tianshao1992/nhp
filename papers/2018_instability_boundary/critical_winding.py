"""叶冠临界预压附近的漏判 / A false zero from a well-resolved reduced winding.

Use the same finite-H orbit, tangent and contour. Only the transfer changes.
Bracket a growing real exponent independently with shifted sparse solves.
"""

from math import tau

import numpy as np
from scipy.optimize import brentq

from .bloch import PAPER
from .full_symmetry import hill
from .mesh_symmetry import Mesh, Orbit
from .projected_winding import InsufficientBasis, ProjectedStrip, projection, refined
from .winding import Strip, tangent_blocks

# Signed offsets from each order's own upper crossing, in micronewtons.
OFFSETS = {15: -0.01, 31: -0.1}


def transverse(model, sigma):
    """Positive harmonics of k=2, including DC. The dual order 6 is reciprocal."""
    G = model.transfer(sigma, False)[0]
    return G[0, 4 * model.order + 1 :: 4]


def unchecked(model, J):
    """Keep the phase check and the same right edge, omit only the FE error bound."""
    strip = Strip(model.lam, model.residue, model.frequency, model.order)
    strip.right = model.right
    return strip.trace(J)


def checked(model, J):
    try:
        count = model.trace(J)
    except InsufficientBasis:
        return dict(status="unresolved", even=None, odd=None, eta=model.worst)
    return dict(status="accepted", even=count["even"], odd=count["odd"], eta=model.worst)


def growth_bracket(predicted, direct):
    """预测只选括区 / Accept the bracket only if two direct real determinants change sign."""
    z = brentq(predicted, 0, 1e-4, xtol=5e-15)
    a, b = 0.99 * z, 1.01 * z
    left, right = direct(a), direct(b)
    if not (0 < a < b and -np.inf < left < 0 < right < np.inf):
        raise ArithmeticError("positive growth not bracketed by direct solves")
    return dict(lower_z=a, upper_z=b, lower_det=left, upper_det=right)


def alternating(direct, drive, order):
    """EO4 orbit uses k=0,4 by harmonic parity. The transverse block uses k=2."""
    even = direct[0].reshape(-1, 4)  # k = 0, 2, 4, 6
    h = np.arange(order + 1)
    base = even[h, 2 * (h % 2)]
    base[0] = base[0].real
    free = np.zeros_like(base)
    free[1] = drive
    return Orbit(base, free, even[h, 1])


def study(orders, solver):
    mesh = Mesh(3, solver)
    sectors, f, direct, _ = refined(3, max(orders), solver)
    drive = mesh.gain(4, tau * f, True)[1]
    # The projected bases depend on the mesh, not on H or p.
    bases = {n: [projection(s, n, solver) for s in sectors] for n in (8, 48, 64, 80)}
    for H in orders:
        models = {n: ProjectedStrip(data, f, H) for n, data in bases.items()}
        errors = {n: m.check(direct[:, : 4 * (H + 1)]) for n, m in models.items()}
        orbit = alternating(direct, drive, H)
        critical = brentq(lambda p: np.linalg.det(orbit.matrix(p)), 0.16, 0.21, xtol=5e-15)
        pressure = critical + OFFSETS[H] * 1e-6
        x, tangent = orbit.solution(pressure)
        # 邻接接头相差半周期 / Shift by π on odd joints.
        phase = (-1.0) ** np.outer(np.arange(H + 1), np.arange(8))
        J = tangent_blocks(x[:, None] * phase, pressure)

        def determinant(g):
            return np.linalg.det(hill(g, tangent))

        bracket = growth_bracket(
            lambda z: determinant(transverse(models[80], z)),
            lambda z: determinant(mesh.transverse(f, H, z, True)),
        )
        raw = unchecked(models[8], J)
        for n, model in models.items():
            yield dict(
                H=H,
                Hz=f,
                critical_N=critical,
                pressure_N=pressure,
                direct_det=determinant(orbit.transverse),
                raw_det=determinant(transverse(models[8], 0)),
                raw_even=raw["even"],
                raw_odd=raw["odd"],
                raw_points=raw["points"],
                raw_phase=raw["max_phase"],
                size=n,
                error_um_N=errors[n],
                **checked(model, J),
                **bracket,
            )


def main():
    import argparse

    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--order", type=int, nargs="+", choices=OFFSETS, default=tuple(OFFSETS))
    args = parser.parse_args()
    rows = []
    for row in study(args.order, args.solver):
        print(row, flush=True)
        rows.append(row)
        table(PAPER, "critical_winding_s3", rows)


if __name__ == "__main__":
    main()
