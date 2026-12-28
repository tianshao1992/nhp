"""TD-13 叶轮频响 / Bonded T10 impeller, with optional prestress and geometry controls."""

import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.spatial import cKDTree

from nhp.fem import ShiftedKrylov, pardiso_sequence
from nhp.fem.cyclic import trace
from research.mistuning import finite_spin, prestress
from research.mistuning import impeller as td
from research.mistuning.prestress import factor
from research.mistuning.reduction import Sector
from research.sector_mesh.t10 import assemble_t10, pressure_t6, shape_t6


def project(points, faces, *, offset_rotation=False):
    """T6 normal projections. Keep only converged interior feet on nearby triangles."""
    k = min(18, len(faces))
    _, indices = cKDTree(faces.mean(1)).query(points, k=list(range(1, k + 1)))
    nodes = faces[indices.ravel()]
    y = np.repeat(points, k, axis=0)
    uv = np.full((len(y), 2), 1 / 3.0)
    for _ in range(8):
        n, du, dv = shape_t6(uv)
        jac = np.stack((du, dv), axis=1) @ nodes
        gap = y - np.einsum("ij,ijk->ik", n, nodes)
        step = np.linalg.solve(jac @ jac.transpose(0, 2, 1), jac @ gap[:, :, None])
        uv = np.clip(uv + step[:, :, 0], -0.5, 1.5)
    bary = np.c_[1 - uv.sum(1), uv]
    n, du, dv = shape_t6(uv)
    gradient = np.stack([du, dv], axis=1)
    jac = gradient @ nodes
    normal = np.cross(jac[:, 0], jac[:, 1])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    diff = y - np.einsum("ij,ijk->ik", n, nodes)
    offset = (diff * normal).sum(1)
    tangent = np.linalg.norm(diff - offset[:, None] * normal, axis=1)
    # A more interior point can be on the wrong surface if two patches overlap.
    valid = (bary.min(1) >= -1e-7) & (tangent < 1e-9)
    distance = np.where(valid, abs(offset), np.inf).reshape(-1, k)
    row = np.arange(len(points)) * k + distance.argmin(1)
    if not valid[row].all():
        raise ValueError("T6 projection outside patch or excessive tangential error")
    weights = n[row]
    if offset_rotation:
        # x_s=N X + g n. Linearize the unit normal at fixed foot and offset g.
        # J δn = −δJ n, nᵀ δn = 0. This preserves infinitesimal rigid rotations.
        j, jt = jac[row], jac[row].transpose(0, 2, 1)
        h = (jt @ np.linalg.solve(j @ jt, gradient[row])).transpose(0, 2, 1)
        weights = weights[:, :, None, None] * np.eye(3)
        weights -= offset[row, None, None, None] * h[..., None] * normal[row, None, None, :]
    return weights, indices.ravel()[row], offset[row]


def adjusted(mesh):
    """Local mesh sensitivity test. Keep both cuts, the two tie surfaces and probes."""
    from research.sector_mesh.curved import adjust, bounds

    fixed = np.unique(
        np.concatenate(
            [
                a.ravel()
                for a in (mesh.low, mesh.high, mesh.fixed, mesh.shroud, mesh.impeller, mesh.probes)
            ]
        )
    )
    x = mesh.xyz * 1e-3
    y = adjust(x, mesh.tetra, fixed=fixed)
    movement = np.linalg.norm(y - x, axis=1)
    print(
        "Moved, max [µm], minimum relative bound",
        np.count_nonzero(movement > 1e-13),
        movement.max() * 1e6,
        bounds(y, mesh.tetra).min(),
    )
    f, g = (pressure_t6(p, mesh.pressure, 20e6) for p in (x, y))
    print(
        "Pressure change, nodal / resultant",
        np.linalg.norm(f - g) / np.linalg.norm(f),
        np.linalg.norm((f - g).sum(0)) / np.linalg.norm(f.sum(0)),
    )
    return replace(mesh, xyz=np.where(movement[:, None] > 0, y * 1e3, mesh.xyz))


def model(mesh, *, mass_order=2, strict=True, offset_rotation=False):
    """Tie the impeller slave surface to the shroud. Use mm → m, tonne/mm³ → kg/m³."""
    x = mesh.xyz * 0.001
    fe = assemble_t10(
        x,
        mesh.tetra,
        young=td.E * 1e6,
        poisson=td.NU,
        density=td.RHO * 1e12,
        strict=strict,
        mass_order=mass_order,
    )
    slave = np.unique(mesh.impeller)
    n, face, gap = project(x[slave], x[mesh.shroud], offset_rotation=offset_rotation)
    print("Normal offsets [µm]", 1e6 * np.percentile(gap, [0, 50, 100]))
    if not offset_rotation:
        n = n[:, :, None, None] * np.eye(3)
    rows = 3 * slave[:, None, None, None] + np.arange(3)[:, None]
    cols = 3 * mesh.shroud[face, :, None, None] + np.arange(3)
    rows, cols = np.broadcast_arrays(rows, cols)
    tie = sparse.csr_matrix((n.ravel(), (rows.ravel(), cols.ravel())), (x.size,) * 2)
    tie.eliminate_zeros()
    rotation = td.rotate(np.eye(3)).T
    t = trace(len(x), np.union1d(mesh.fixed, slave), [(mesh.low, mesh.high)], rotation)
    t0, t1 = (a + tie @ a for a in t)
    force = pressure_t6(x, mesh.pressure, 20e6)
    np.testing.assert_allclose(force.sum(0), td.resultant(mesh), rtol=1e-6)
    tip = int(mesh.probes.item()) * 3 + 1
    # No varying material in this tuned comparison.
    return Sector(fe.K, fe.M, sparse.csr_matrix(fe.K.shape), t0, t1, force.ravel(), tip)


def prestressed(mesh, part, solver, *, case, modal, steps=4, softening=True):
    """Different static bases for the modal and forced comparisons. Pressure is a dead load."""
    if case == "free":
        return part
    if case not in ("linear", "nonlinear") or (case == "linear" and not modal):
        raise ValueError("The linear prestress reference is for modal analysis only")
    t = part.t0 + part.t1
    x = mesh.xyz * 1e-3
    material = dict(young=td.E * 1e6, poisson=td.NU)
    speed = 3000.0 if case == "linear" else 6000.0
    soft = speed**2 * part.m @ sparse.diags(np.tile([1.0, 0.0, 1.0], len(x)))
    if case == "linear":
        load = t.T @ (soft @ x.ravel() + part.force)
        with factor(t.T @ part.k @ t, solver) as solve:
            u = t @ solve(load)
        residual = np.linalg.norm(t.T @ (part.k @ u) - load) / np.linalg.norm(load)
        if not residual < 1e-7:
            raise ArithmeticError(f"Static load residual {residual:g}")
        print("Linear static relative residual", residual)
        k = part.k + prestress.geometric(x, mesh.tetra, u.reshape(x.shape), **material) - soft
    else:
        state = finite_spin.equilibrium(
            x,
            mesh.tetra,
            part.m,
            t,
            **material,
            speed=speed,
            axis=1,
            thermal=td.ALPHA * 28,
            load=part.force if modal else None,
            steps=steps,
            solver=solver,
        )
        k = state.stiffness
        print(
            "Static base, modal",
            modal,
            "maximum [mm]",
            np.linalg.norm(state.displacement, axis=1).max() * 1e3,
            "residuals",
            state.history,
        )
    return replace(part, k=k if softening else k + soft)


def spectrum(part, solver):
    """First ten ordered ring modes, assuming positive mass and stiffness."""
    frequencies = []
    next_wave = []
    for j in range(td.SECTORS // 2 + 1):
        t = part.trace(j, td.SECTORS)
        k, m = ((t.conj().T @ q @ t).tocsr() for q in (part.k, part.m))
        with factor(k, solver) as solve:
            inv = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
            lam, v = eigsh(
                k,
                k=11,
                M=m,
                sigma=0.0,
                OPinv=inv,
                v0=np.random.default_rng(20).normal(size=k.shape[0]),
                tol=1e-11,
            )
        inertial = (m @ v) * lam
        err = np.linalg.norm(k @ v - inertial, axis=0) / np.linalg.norm(inertial, axis=0)
        if not (lam.min() > 0 and err.max() < 1e-6):
            raise ArithmeticError(f"Invalid eigenpairs for wave {j}: {err}")
        values = np.sqrt(np.sort(lam)) / 2 / np.pi
        print(j, "Hz", values, "relative residual", err.max(), flush=True)
        frequencies.extend(np.repeat(values, 1 if j == 0 else 2))
        next_wave.append(values[-1])
    ordered = np.sort(frequencies)
    if min(next_wave) <= ordered[9] * (1 + 1e-8):
        raise ArithmeticError("Increase wave order to resolve the tenth ring frequency")
    print(
        "Gap after ten and wave cutoff margin [Hz]",
        ordered[10] - ordered[9],
        min(next_wave) - ordered[9],
    )
    return ordered[:10]


def response(part, hz, solver, *, direct=False, reuse=False, tol=1e-7, dimension=32):
    """One real K factor for EO0 under constant structural loss, or direct complex solves."""
    t = part.t0 + part.t1
    k, m = ((t.T @ q @ t).tocsr() for q in (part.k, part.m))
    f = t.T @ part.force
    z = 1 + 0.02j
    shifts = (2 * np.pi * np.asarray(hz)) ** 2 / z
    result = []
    if reuse:
        if not direct or solver != "pardiso":
            raise ValueError("Symbolic reuse requires the direct PARDISO path")
        with pardiso_sequence((k - shifts[0] * m).tocsr(), threads=1) as solve:
            for i, shift in enumerate(shifts):
                a = (k - shift * m).tocsr()
                if i:
                    solve.refactor(a)
                u = solve(f)
                res = np.linalg.norm(a @ u - f) / np.linalg.norm(f)
                result.append(((t @ u)[part.tip] / z, res, 0))
    elif direct:
        for shift in shifts:
            a = k - shift * m
            with factor(a, solver) as solve:
                u = solve(f)
            res = np.linalg.norm(a @ u - f) / np.linalg.norm(f)
            result.append(((t @ u)[part.tip] / z, res, 0))
    else:
        with factor(k, solver) as solve:

            def inverse(v):
                w = solve(np.c_[v.real, v.imag])
                return w[:, 0] + 1j * w[:, 1]

            pencil = ShiftedKrylov(k, m, f, 0.0, inverse, max_basis=dimension)
            for shift in shifts:
                state = pencil.solve(shift, rtol=tol)
                result.append(((t @ state.x)[part.tip] / z, state.residual, state.dimension))
    u, err, dims = map(np.asarray, zip(*result))
    if not np.all(err <= tol):
        raise ArithmeticError(f"Residual {err.max():g} exceeds {tol:g}, dimension {dims.max()}")
    return u, err, dims


def timing(part, hz, repeats=3):
    """Same frequencies and accuracy gate, including first factorizations for each sweep."""
    times = {mode: [] for mode in ("shifted", "refactor", "direct")}
    for i in range(repeats + 1):
        outputs = {}
        for mode in list(times)[:: 1 if i % 2 == 0 else -1]:
            start = perf_counter()
            u, err, dims = response(
                part, hz, "pardiso", direct=mode != "shifted", reuse=mode == "refactor"
            )
            elapsed = perf_counter() - start
            print(i, mode, elapsed, err.max(), dims.max(), flush=True)
            outputs[mode] = u
            if i:
                times[mode].append(elapsed)
        ref = outputs["direct"]
        for mode, u in outputs.items():
            error = np.linalg.norm(u - ref) / np.linalg.norm(ref)
            print(mode, "relative complex difference", error, flush=True)
            if not error < 1e-7:
                raise ArithmeticError("Different physical responses")
    for mode, runs in times.items():
        print(mode, "seconds [min, median, max]", np.percentile(runs, [0, 50, 100]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("pardiso", "scipy"), default="scipy")
    parser.add_argument("--mass", choices=("four", "affine", "exact"), default="four")
    parser.add_argument("--case", choices=("free", "linear", "nonlinear"), default="free")
    parser.add_argument("--no-softening", action="store_true")
    parser.add_argument(
        "--offset-rotation",
        action="store_true",
        help="Linearized rotation of the initial normal gap",
    )
    parser.add_argument("--steps", type=int, default=4)
    mesh_choice = parser.add_mutually_exclusive_group()
    mesh_choice.add_argument(
        "--adjust", action="store_true", help="Test corrected midside positions on a copy"
    )
    mesh_choice.add_argument(
        "--allow-curved-warning",
        action="store_true",
        help="Accept the known 23 corner defects for this numerical comparison only",
    )
    parser.add_argument("--spectrum", action="store_true")
    parser.add_argument("--modal-only", action="store_true")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument(
        "--timing", action="store_true", help="Long repeated timing on oneMKL PARDISO"
    )
    args = parser.parse_args()
    if args.case == "linear" and not args.modal_only:
        parser.error("The linear reference requires --modal-only")
    if args.modal_only and (args.direct or args.timing):
        parser.error("Modal analysis has no direct frequency sweep or timings")
    if args.case == "free" and args.no_softening:
        parser.error("No spin softening exists in the free case")
    mesh = td.read()
    if args.adjust:
        mesh = adjusted(mesh)
    raw = model(
        mesh,
        strict=not args.allow_curved_warning,
        offset_rotation=args.offset_rotation,
        mass_order={"four": 2, "affine": "affine", "exact": 7}[args.mass],
    )
    opts = dict(case=args.case, steps=args.steps, softening=not args.no_softening)
    if args.spectrum or args.modal_only:
        base = prestressed(mesh, raw, args.solver, modal=True, **opts)
        start = perf_counter()
        values = spectrum(base, args.solver)
        reference = td.reference(args.case)
        print("Spectrum seconds", perf_counter() - start)
        print(
            "Computed, published [Hz], deviation [%]",
            np.c_[values, reference, 100 * (values / reference - 1)],
        )
        del base
    if args.modal_only:
        return
    part = prestressed(mesh, raw, args.solver, modal=False, **opts)
    print("Active sector DOFs", part.t0.shape[1])
    hz = np.linspace(1200, 5500, 21)[1:]
    if args.timing:
        if args.solver != "pardiso":
            parser.error("--timing requires --solver pardiso")
        timing(part, hz)
        return
    start = perf_counter()
    u, err, dims = response(part, hz, args.solver)
    print("Shifted seconds", perf_counter() - start, "residual", err.max(), "basis", dims.max())
    print("Hz / |UY| [mm]", np.c_[hz, abs(u) * 1e3])
    print(
        "2920 Hz [mm], computed and published sector",
        abs(u[hz == 2920]) * 1e3,
        td.uy_2920(args.case),
    )
    if args.direct:
        start = perf_counter()
        ref, err, _ = response(part, hz, args.solver, direct=True)
        print("Direct seconds", perf_counter() - start, "residual", err.max())
        print("Relative complex difference", np.linalg.norm(ref - u) / np.linalg.norm(ref))


if __name__ == "__main__":
    main()
