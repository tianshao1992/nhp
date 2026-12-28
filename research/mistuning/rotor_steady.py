"""Rotor 67 单扇区 / Candidate solid tie and rotating reference model."""

from research.full_annulus import td45
from research.mistuning import pressure, rotor67, spin_batch, td45_quadrature
from research.mistuning.reduction import Sector
from research.mistuning.rotor_tie import solid_tie


def operating_point(
    path=td45.DEFAULT,
    *,
    solver="scipy",
    speed=1680.0,
    rise=28.0,
    steps=2,
    method="shared",
    order=9,
    predictor=True,
    law="log",
    solid=True,
    auto=True,
    return_state=False,
):
    """Use one static state for all operators. No aerodynamic feedback in the preload.

    The log law uses the symmetric terms of the Jaumann rate. Green gives the
    consistent total Lagrangian control. The tie is fixed in the reference mesh.
    auto=True models ETCONTROL,SET. False retains the explicit KEYOPT(2)=1 control.
    """
    x, cells, faces, groups, panels, samples, tip, delta = rotor67.inputs(path)
    force = pressure.mapped_force(x, cells, panels, samples, method=method, order=order)
    if solid:
        t0, t1 = solid_tie(x, cells, faces[0], faces[2], *groups)
    else:
        t0, t1 = rotor67.constraints(x, faces[0], faces[2], *groups)
    m = td45_quadrature.mass(x, cells, density=7840)
    rule = td45_quadrature.auto_groups if auto else td45_quadrature.groups
    options = dict(young=220e9, poisson=0.3, quadrature=rule, law=law)
    thermal = 1.2e-5 * rise
    state = spin_batch.equilibrium(
        spin_batch.Tangent(x, cells, **options),
        m,
        t0 + t1,
        speed=speed,
        thermal=thermal,
        steps=steps,
        solver=solver,
        predictor=predictor,
    )
    # Keep the same equilibrium, with neither disk nor spin softening in the blade perturbation.
    blade, _ = spin_batch.Tangent(x, cells[:1140], **options)(state.displacement, thermal)
    part = Sector(state.stiffness, m, blade, t0, t1, force, tip)
    if return_state:
        return part, delta, state
    return part, delta
