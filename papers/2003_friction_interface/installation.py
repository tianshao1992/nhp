"""装配过盈、局部初始间隙与动态分离 / EO4 with a frictionless installation step."""

import argparse
from dataclasses import dataclass, replace
from importlib import import_module

import numpy as np

from nhp.fem.preload import NormalState, normal_contact
from nhp.forces.jenkins import ClosureError
from papers.disk import factor
from papers.shroud import Anchor, Case, interpolate, recover, sectors

peaks = import_module("papers.2006_direct_resonance.distributed")
history = import_module("papers.2006_direct_resonance.continuous")
pressure = import_module("papers.2011_multiparametric_peaks.pressure")
PAPER = "2003_friction_interface"


@dataclass
class Installation:
    static: NormalState
    total: Anchor
    incremental: Anchor

    def shift(self):
        """Add the static compression and normal reaction to the incremental orbit."""
        a = self.static
        return np.maximum(a.compression, 0), a.load

    def preload_slope(self):
        """d(N/w)/dkn at fixed installation, with a strictly closed joint."""
        a = self.static
        if np.any(a.load <= 0):
            raise ArithmeticError("Open patches also require a clearance derivative")
        area = self.incremental.surf.area
        return a.derivative(a.load / (area * self.incremental.law.kn**2)) / area


def assemble(model, overlap):
    """Free assembly interference δ in µm. Positive values close the joint.

    The initial shear stress vanishes. The dynamic solution may change the
    mean normal and tangential forces. We do not update the structural K.
    """
    area, law = model.surf.area, model.law
    g = model.surf.project(model.base[:1])[0][0].real
    stiffness = law.kn * area
    static = normal_contact(g[::3, ::3], stiffness, overlap)
    # q_total = Bu + offset. Tangential displacement is measured from installation.
    offset = (g[:, ::3] @ static.load).reshape(-1, 3)
    offset[:, 0] = overlap
    total = replace(
        model,
        surf=replace(model.surf, offset=offset),
        law=replace(law, preload=0),
        preload_offset=None,
    )
    # q_increment = B(u-u_static) − gap. The spring subtracts each static load.
    clearance = np.zeros_like(offset)
    clearance[:, 0] = -static.gap
    p = static.load.sum()
    incremental = replace(
        model,
        surf=replace(model.surf, offset=clearance),
        law=replace(law, preload=p),
        preload_offset=static.load / area - p,
    )
    return Installation(static, total, incremental)


def static_check(frame, mount, solver="scipy"):
    """Recover the full static field with one net load, independent of port columns."""
    surface = mount.total.surf
    normal = (surface.lift.T @ frame.ports[:-1])[::3]
    load = mount.static.load
    rhs = -normal.T @ load
    with factor(frame.stiffness, solver) as solve:
        u = solve(rhs)
    approach = surface.offset[:, 0] + 1e6 * (normal @ u)
    # Check equilibrium and compatibility separately. k times roundoff can dwarf N.
    residual = np.linalg.norm(frame.stiffness @ u - rhs)
    gap_error = np.max(abs(approach - mount.static.compression))
    if not (residual < 1e-7 and gap_error < 1e-8):
        raise ArithmeticError("Unresolved installation force or approach")
    return dict(static_bound_N=residual, static_jump_um=gap_error)


def response(model, hz, initial=None):
    eq = model.balance(hz)
    if model.law.method == "continuous":
        orbit, _ = eq.newton(initial, with_tangent=True)
    else:
        orbit = eq.newton(initial, fallback=1e-7)
    return Case(model.surf, model.law, orbit, model.grid)


def verify(frames, joint, hz, actual, other, solver="scipy"):
    """Check both coordinate choices at the same full-field orbit."""
    static = static_check(frames[0], joint, solver)
    model = joint.incremental
    maps = interpolate(model.base, model.modes, model.ref, hz)
    (actual, a), (other, b) = recover(frames, hz, [actual, other], solver, responses=maps)
    shift, force = joint.shift()
    du = other.orbit.displacement - actual.orbit.displacement
    df = other.orbit.reaction - actual.orbit.reaction
    du[0, :, 0] -= shift
    df[0, :, 0] -= force
    mismatch = np.max(abs(du))
    mismatch_f = np.max(abs(df))
    if not (mismatch < 1e-7 and mismatch_f < 1e-8):
        raise ArithmeticError(f"Different installed orbits: {mismatch:g} µm, {mismatch_f:g} N")
    return dict(
        preload_N=model.law.preload,
        static_open=int(np.sum(joint.static.gap > 0)),
        max_gap_um=max(joint.static.gap),
        **static,
        **actual.metrics(),
        field_bound_N=max(a["field_bound_N"], b["field_bound_N"]),
        change_um=mismatch,
        change_N=mismatch_f,
    )


def compare(frames, model, overlap, hz, solver="scipy"):
    """Two independent coordinate choices and one deliberately omitted initial gap."""
    joint = assemble(model, overlap)
    inc = joint.incremental
    actual = response(inc, hz)
    other = response(joint.total, hz)
    row = verify(frames, joint, hz, actual, other, solver)
    # A failure of the deliberately altered model must not erase an accepted pair.
    if row["static_open"]:
        ignored = replace(inc, surf=replace(inc.surf, offset=None))
        maps = interpolate(model.base, model.modes, model.ref, hz)
        try:
            [(case, check)] = recover(frames, hz, [response(ignored, hz)], solver, responses=maps)
        except (ArithmeticError, ClosureError) as exc:
            return dict(
                **row,
                neglected_failure=str(exc),
                neglected_um=None,
                neglected_work_uJ=None,
                neglected_open_area_time=None,
                neglected_bound_N=None,
            )
        metrics, bound = case.metrics(), check["field_bound_N"]
    else:
        metrics, bound = row, row["field_bound_N"]
    return dict(
        **row,
        neglected_failure="",
        neglected_um=metrics["axial_um"],
        neglected_work_uJ=metrics["work_uJ"],
        neglected_open_area_time=metrics["open_area_time"],
        neglected_bound_N=bound,
    )


def target_overlap(model, preload):
    """Exact overlap for a specified strictly compressed equilibrium."""
    area = model.surf.area
    p = np.broadcast_to(preload, area.shape)
    if np.iscomplexobj(p) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Positive reference loads required")
    g = model.surf.project(model.base[:1])[0][0].real[::3, ::3]
    return p / model.law.kn + g @ (p * area)


def fixed_fit(frames, model, peak, solver="scipy", *, steps=(0.001, 0.0005)):
    """Compare dA/dkn at fixed fit and fixed preload at the SAME nominal peak."""
    area, law = model.surf.area, model.law
    if (
        model.preload_offset is not None
        or model.surf.offset is not None
        or law.method != "continuous"
        or peak.case.orbit.preload_offset is not None
        or peak.case.surface.offset is not None
        or peak.case.law != law
    ):
        raise ValueError("Require a uniform positive preload and continuous contact")
    delta = target_overlap(model, law.preload)
    mount = assemble(model, delta)
    static = static_check(frames[0], mount, solver)
    if not np.allclose(mount.static.load, area * law.preload, atol=1e-12, rtol=1e-10):
        raise ArithmeticError("Reference preload not recovered")
    # d[(G+diag(1/(w kn)))N]/dkn = 0 at fixed δ. Hold K and mode shapes fixed.
    direction = mount.preload_slope()
    check = peaks.verify(frames, model, peak, solver, preload_direction=direction)
    fixed_load = check["full_dA_dkn"]
    fixed_overlap = fixed_load + check["full_dA_dtilt"]
    base = dict(
        hz=peak.hz,
        axial_um=peak.amplitude,
        overlap_min_um=delta.min(),
        overlap_max_um=delta.max(),
        fixed_load=fixed_load,
        fixed_fit=fixed_overlap,
        force_slope=area @ direction,
        nominal_bound_N=check["field_bound_N"],
        **static,
    )
    for step in steps:
        if not 0 < step < law.kn:
            raise ValueError("Need a positive perturbation smaller than kn")
        heights = []
        for change in (-step, step):
            changed = replace(model, law=replace(law, kn=law.kn + change))
            # Deliberately use total coordinates for the independent fit check.
            installed = assemble(changed, delta)
            shifted = installed.total
            previous = peak.case.orbit
            q = previous.displacement.copy()
            q[0, :, 0] += installed.shift()[0]
            initial = Case(shifted.surf, shifted.law, replace(previous, displacement=q))
            seed = replace(peak, case=initial)
            top = history.stationary(shifted, seed)
            data = peaks.verify(frames, shifted, top, solver)
            heights.append(data["full_axial_um"])
        fd = (heights[1] - heights[0]) / (2 * step)
        yield dict(**base, step=step, below_um=heights[0], above_um=heights[1], difference=fd)


def main():
    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(1, 2, 3, 5), default=1)
    parser.add_argument("--harmonics", type=int, default=3)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--continuous", action="store_true", help="Rebalance with continuous slip")
    parser.add_argument("--stiffness", action="store_true", help="Re-locate the peak at fixed fit")
    parser.add_argument(
        "--steps",
        nargs="+",
        type=float,
        default=[0.001, 0.0005, 0.00025],
        help="Central stiffness perturbations in N/µm for --stiffness",
    )
    args = parser.parse_args()
    s, h = args.split, args.harmonics
    frames, sampled, guess, _ = peaks.prepare(s, h, 512, args.solver)
    name = f"installed_s{s}_h{h}"
    if args.stiffness:
        seed = peaks.peak(sampled, guess)
        model = history.continuous(sampled)
        model = replace(model, law=replace(model.law, transfer=True))
        peak = history.stationary(model, seed)
        rows = list(fixed_fit(frames, model, peak, args.solver, steps=args.steps))
        for r in rows:
            print(
                f"kn ±{r['step']}: load {r['fixed_load']}, fit {r['fixed_fit']}, fit FD {r['difference']}"
            )
        table(PAPER, name + "_kn", rows)
        return
    model = history.continuous(sampled) if args.continuous else sampled
    _, area, face = sectors(s)
    direction = pressure.radial(face, area)
    rows = []
    for a, b in [(0.5, 0), (0.45, 0.9), (-0.4, 0.9), (-2, 0.8), (-5, 0.8), (10, 1.5)]:
        row = compare(frames, model, a + b * direction, model.ref, args.solver)
        rows.append(dict(hz=model.ref, mean_um=a, slope_um=b, **row))
        baseline = row["neglected_failure"] or f"{row['neglected_work_uJ']:.7f}"
        print(
            f"{a:g} {b:g}: open {row['static_open']}, work {row['work_uJ']:.7f}, no gaps {baseline}"
        )
        table(PAPER, name + "_" + model.law.method, rows)


if __name__ == "__main__":
    main()
