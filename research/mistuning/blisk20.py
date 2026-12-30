"""只读 20 叶整体叶盘 / Verify public code_aster tables and a local MED mesh."""

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from research.mistuning.prestress import factor, geometric, preload

# LFS pointer at DNezzar/Turbomachine_modal_analysis, commit d83c470.
MESH_SHA = "6bf408662f17a3e56c6a054358d07a5af65db0d1748d27f274fdeecdb88a6fc3"


def frequencies(table, log, count=20):
    """Compare the printed rows to unrounded values in the code_aster solver log."""
    if not re.search(r"\b10000 tr/min - liaison SOLIDE\s*$", table, re.M):
        raise ValueError("expected 10000 rpm, rigid bore, no spin softening")
    speeds = re.findall(r"VITESSE=([0-9.E+-]+)", log)
    if len(speeds) != 1 or not np.isclose(float(speeds[0]), 10000 * np.pi / 30, rtol=1e-10):
        raise ValueError("unexpected angular speed in the log")
    if "LIAISON_SOLIDE=" not in log or "RIGI_GEOM" not in log or "RIGI_ROTA" in log:
        raise ValueError("expected rigid, geometrically stiffened run")
    lines = table.splitlines()
    if len(lines) < 4 or lines[3].split() != ["MODE", "F_ARRET", "F_PRECONTRAINT", "ECART_PCT"]:
        raise ValueError("unexpected frequency columns")
    rows = np.loadtxt(lines[4:], ndmin=2)
    if rows.shape != (count, 4) or not np.array_equal(rows[:, 0], np.arange(1, count + 1)):
        raise ValueError("incomplete or unordered mode ranks")
    columns = re.findall(r"LISTE_R=\(([^()]+)\),\s+PARA='(\w+)'", log)
    if [label for _, label in columns] != ["F_ARRET", "F_PRECONTRAINT", "ECART_PCT"]:
        raise ValueError("missing or ambiguous log table")
    data = np.array([[float(v) for v in s.split(",")] for s, _ in columns]).T
    if data.shape != (count, 3) or not np.all(np.isfinite(data)):
        raise ValueError("invalid log values")
    if np.any(data <= 0) or np.any(np.diff(data[:, :2], axis=0) < 0):
        raise ValueError("expected positive sorted frequencies and positive shifts")
    if not np.allclose(rows[:, 1:], data, rtol=0, atol=0.000500001):
        raise ValueError("printed values disagree with the log")
    shift = 100 * (data[:, 1] / data[:, 0] - 1)
    if not np.allclose(shift, data[:, 2], rtol=0, atol=1e-10):
        raise ValueError("inconsistent percent shift in the log")
    return data


def read_med(source):
    """Read the Gmsh MED layout. Return SI coordinates, C3D8 cells and clamped bore indices."""
    import h5py

    with h5py.File(source, "r") as med:
        (mesh,) = med["ENS_MAA"]
        (step,) = med["ENS_MAA"][mesh].values()
        families = {
            f["GRO/NOM"][:].tobytes().rstrip(b" \0"): int(f.attrs["NUM"])
            for f in med["FAS"][mesh]["ELEME"].values()
        }
        xyz = step["NOE/COO"][:].reshape(3, -1).T * 1e-3
        cells = step["MAI/HE8/NOD"][:].reshape(8, -1).T - 1
        faces = step["MAI/QU4/NOD"][:].reshape(4, -1).T - 1
        bore = np.unique(faces[step["MAI/QU4/FAM"][:] == families[b"ALESAGE"]])
        (master,) = step["MAI/PO1/NOD"][:] - 1
    if not np.isfinite(xyz).all() or not 0 <= master < len(xyz) or np.any(xyz[master]):
        raise ValueError("invalid coordinates or reference node")
    if not cells.size or cells.min() < 0 or cells.max() >= len(xyz):
        raise ValueError("invalid HEXA8 connectivity")
    used = np.bincount(cells.ravel(), minlength=len(xyz))
    if not np.array_equal(np.flatnonzero(used == 0), [master]):
        raise ValueError("only the bore master may lie outside the solid")
    if not bore.size or bore.min() < 0 or bore.max() >= len(xyz) or master in bore:
        raise ValueError("invalid ALESAGE")
    # A rigid bore tied to a clamped master is equivalent to clamping all bore nodes.
    # MED→C3D8: reverse the winding on both faces, then remove the unused master.
    cells = cells[:, [0, 3, 2, 1, 4, 7, 6, 5]]
    return np.delete(xyz, master, axis=0), cells - (cells > master), bore - (bore > master)


def sector(x, cells, bore):
    """按单元重心切扇区 / Check periodic nodes and cells before cutting a jagged sector."""
    count = 20
    pitch = 2 * np.pi / count
    c, s = np.cos(pitch), np.sin(pitch)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def advance(points):
        distance, ids = cKDTree(points).query(points @ rotation.T)
        if distance.max() > 1e-10 or len(np.unique(ids)) != len(ids):
            raise ValueError("rotation must be a bijection within 1e-10 m")
        return ids

    node_map = advance(x)
    if not np.array_equal(np.sort(node_map[bore]), np.sort(bore)):
        raise ValueError("the bore restraint must also repeat")
    centers = x[cells].mean(axis=1)
    cell_map = advance(centers)
    if not np.array_equal(np.sort(node_map[cells], axis=1), np.sort(cells[cell_map], axis=1)):
        raise ValueError("rotation changes cell connectivity")
    angles = np.arctan2(centers[:, 1], centers[:, 0])
    keep = np.flatnonzero((angles >= -pitch / 2) & (angles < pitch / 2))
    # Verify every cell belongs to exactly one rotated image of the chosen sector.
    seen = np.zeros(len(cells), int)
    image = keep
    for _ in range(count):
        seen[image] += 1
        image = cell_map[image]
    if not np.all(seen == 1) or not np.array_equal(image, keep):
        raise ValueError("sector images must tile the wheel exactly once")
    nodes, inverse = np.unique(cells[keep], return_inverse=True)
    low = np.flatnonzero(np.isin(node_map[nodes], nodes))
    high = np.searchsorted(nodes, node_map[nodes[low]])
    fixed = np.flatnonzero(np.isin(nodes, bore))
    active = len(nodes) - len(np.union1d(high, fixed))
    if count * active != len(x) - len(bore):
        raise ValueError("periodic and clamped DOFs do not match the ring")
    return x[nodes], inverse.reshape(-1, 8), fixed, low, high, rotation


def spin_stiffness(x, cells, stiffness, mass, trace, rpm, solver="scipy"):
    """Check integrated stress forces, total force and moment before accepting the tangent."""
    state = preload(x, stiffness, mass, trace, rpm, solver)
    kg, internal = geometric(
        x, cells, state.displacement, young=110e9, poisson=0.31, return_force=True
    )
    applied = state.reaction + state.load
    norm = np.linalg.norm
    scale = norm(applied)
    stress_error = norm(internal - applied) / scale
    balance = norm(applied.sum(axis=0)) / norm(state.load.sum(axis=0))
    torque = norm(np.cross(x, applied).sum(axis=0)) / (scale * norm(x, axis=1).max())
    if not np.all(np.array([stress_error, balance, torque]) < 1e-7):
        raise ArithmeticError("initial stress, force or moment does not balance")
    print(
        f"Sector load [N]: {state.load.sum(axis=0)}, max |u| [m]: {norm(state.displacement, axis=1).max():.7g}"
    )
    print(
        f"Static residual {state.residual:.3g}, stress {stress_error:.3g}, force {balance:.3g}, torque {torque:.3g}"
    )
    return stiffness + kg


def spectrum(part, solver="scipy", rpm=0):
    """两种刚度共用分解路径 / Lowest two modes on each of eleven independent waves."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    from nhp.fem import assemble_h8
    from nhp.fem.cyclic import trace

    points, elements, fixed, low, high, rotation = part
    fe = assemble_h8(points, elements, young=110e9, poisson=0.31, density=4430)
    t0, t1 = trace(len(points), fixed, [(low, high)], rotation)

    stiffness = fe.K
    if rpm:
        stiffness = spin_stiffness(points, elements, fe.K, fe.M, t0 + t1, rpm, solver)

    def solve(nd):
        phase = np.exp(-1j * nd * np.pi / 10)
        t = t0 + (phase.real if nd in (0, 10) else phase) * t1
        m, k = (t.conj().T @ a @ t for a in (fe.M, stiffness))
        # 静止、固支、正定 / Symmetric sparsity ordering on the clamped stiffness.
        with factor(k, solver) as solve:
            inverse = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
            start = np.random.default_rng(10).standard_normal(k.shape[0])
            lam, v = eigsh(k, k=2, M=m, sigma=0, OPinv=inverse, tol=1e-10, v0=start)
        kv = k @ v
        error = np.linalg.norm(kv - (m @ v) * lam, axis=0) / np.linalg.norm(kv, axis=0)
        if not (np.all(lam > 0) and np.all(error < 1e-7)):
            raise ArithmeticError(f"unreliable eigenpair at ND {nd}")
        return np.sqrt(np.sort(lam)) / (2 * np.pi), error.max()

    for nd in range(11):
        hz, residual = solve(nd)
        yield nd, hz, residual


def check_family(modes, reference):
    """ND=0,10 are singlets. Exclude intruders from the next family before comparing ranks."""
    if np.shape(reference) != (20,):
        raise ValueError("expected twenty ranked frequencies")
    modes = list(modes)
    if [nd for nd, _, _ in modes] != list(range(11)):
        raise ValueError("expected all eleven independent waves")
    hz = np.stack([values for _, values, _ in modes])
    residual = np.asarray([value for _, _, value in modes])
    if (
        hz.shape != (11, 2)
        or not np.isrealobj(hz)
        or not np.all(np.isfinite(hz) & (hz > 0))
        or residual.shape != (11,)
        or not np.isrealobj(residual)
        or not np.all(np.isfinite(residual) & (residual >= 0))
    ):
        raise ValueError("expected positive frequencies and nonnegative finite residuals")
    first, second = hz.T
    # A rounded doublet can have a positive gap. Screen both sides of every
    # wave before ranking. The relative residual is not an eigenvalue bound.
    eps = np.finfo(hz.dtype if hz.dtype.kind == "f" else float).eps
    band = np.maximum(32 * eps, residual)
    if not (np.min(second * (1 - band)) > np.max(first * (1 + band))):
        raise ValueError("cannot identify a separated first family")
    ring = np.sort(np.r_[first, first[1:-1]])
    error = np.max(abs(ring - reference))
    if not error < 1e-3:
        raise ArithmeticError(f"modal spectrum differs by {error:g} Hz")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="local code_aster case")
    parser.add_argument("--mesh", action="store_true", help="also check the pinned local MED")
    parser.add_argument("--stationary", action="store_true", help="recompute 11 waves at rest")
    parser.add_argument("--rotating", action="store_true", help="recompute at 10000 rpm")
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    args = parser.parse_args()
    source = args.folder / "modal_roue"
    data = frequencies(
        source.with_suffix(".resu").read_text(encoding="utf8"),
        source.with_suffix(".mess").read_text(encoding="utf8"),
    )
    print(f"20 ranks, 10000 rpm. Shift: {data[:, 2].min():.4f} to {data[:, 2].max():.4f} %")
    if args.mesh or args.stationary or args.rotating:
        with (args.folder / "roue_aubagee.med").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != MESH_SHA:
                raise ValueError("expected the original MED binary, not a Git LFS pointer")
            stream.seek(0)
            x, cells, bore = read_med(stream)
        part = sector(x, cells, bore)
        points, elements, fixed, low, high, _ = part
        print(f"Ring: {len(cells)} H8, {3 * (len(x) - len(bore))} free DOFs")
        print(f"Sector: {len(points)} nodes, {len(elements)} H8, {len(low)} periodic pairs")
        print(f"Sector free DOFs: {3 * (len(points) - len(np.union1d(fixed, high)))}")
        for index, enabled in enumerate((args.stationary, args.rotating)):
            if not enabled:
                continue
            modes = []
            rpm = 10000 * index
            for nd, hz, residual in spectrum(part, args.solver, rpm):
                print(f"ND {nd:2d}: {hz[0]:.8f}, {hz[1]:.8f} Hz, max residual {residual:.3g}")
                modes.append((nd, hz, residual))
            print(f"Max difference at {rpm} rpm: {check_family(modes, data[:, index]):.3g} Hz")


if __name__ == "__main__":
    main()
