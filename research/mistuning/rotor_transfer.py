"""Rotor 67 载荷与刚度失谐 / TD-45 pressure transfer and blade perturbation."""

from dataclasses import replace
from zipfile import ZipFile

import numpy as np
from scipy import sparse

from research.full_annulus import td45
from research.mistuning import aero, rotor67, rotor_mapping, rotor_steady, td45_quadrature


def blade_perturbation(tangent, mass, speed):
    """名义旋转叶片刚度 / Proportional stiffness perturbation at fixed spin about Z."""
    if (
        not np.isfinite(speed)
        or tangent.shape != mass.shape
        or tangent.shape[0] != tangent.shape[1]
        or tangent.shape[0] % 3
    ):
        raise ValueError("Expected xyz matrices of equal size and a finite spin rate")
    plane = np.tile([1.0, 1.0, 0.0], tangent.shape[0] // 3)
    return tangent - speed**2 * mass @ sparse.diags(plane)


def _blade(x, cells, faces):
    nodes = np.unique(cells[:1140])
    root = np.unique(faces[0])
    interior = np.setdiff1d(nodes, root)

    def dofs(n):
        return (3 * n[:, None] + np.arange(3)).ravel()

    return td45_quadrature.mass(x, cells[:1140], density=7840), dofs(interior), dofs(root)


def _loads(path, x, panels, samples, mode):
    """Two different source clouds. One transfer for all 16 induced pressures."""
    center, force = rotor_mapping.panels(x, panels)
    external = rotor_mapping.interpolation(samples[:, :3], center)
    with ZipFile(path) as archive:
        points, values = aero._pressures(archive)
    induced = rotor_mapping.interpolation(points, center)
    drive = force @ (external @ (samples[:, 3] + 1j * samples[:, 4]))
    coeff = aero.coefficients((mode @ force) @ (induced @ values))
    return drive, coeff


def operating_point(path=td45.DEFAULT, *, solver="scipy", mapped=True, spin=True, hot=True):
    """Return sector, stiffness pattern and aero feedback in physical coordinates.

    mapped selects centroid loads for EO2 and all aerodynamic coefficients.
    spin includes the blade centrifugal load stiffness only in the perturbation.
    hot computes participation using the rotating hot blade. The independent
    CFX work projection always uses the prescribed separate blade solve.
    """
    sector, delta = rotor_steady.operating_point(path, solver=solver)
    part, feedback = with_feedback(sector, path, solver=solver, mapped=mapped, spin=spin, hot=hot)
    return part, delta, feedback


def with_feedback(sector, path=td45.DEFAULT, *, solver="scipy", mapped=True, spin=True, hot=True):
    """Attach TD-45 pressure and feedback to the default rotor_steady sector exactly once."""
    aero_mode = aero.study(path, solver=solver)
    x, cells, faces, _, panels, samples, tip, _ = rotor67.inputs(path)
    mass, inside, _ = _blade(x, cells, faces)
    stiffness = blade_perturbation(sector.blade, mass, aero.SPEED)
    if spin:
        sector = replace(sector, blade=stiffness)
    coeff, coordinate = aero_mode.coefficients, aero_mode.coordinate
    if mapped:
        force, coeff = _loads(path, x, panels, samples, aero_mode.mode)
        sector = replace(sector, force=force)
    if hot:
        trace = sparse.eye(x.size, format="csr")[:, inside]
        _, coordinate, _, _ = aero._first_mode(stiffness, mass, trace, tip, solver)
    return sector, aero.Feedback(coeff, coordinate)
