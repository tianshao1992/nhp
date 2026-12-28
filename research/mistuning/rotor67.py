"""Rotor 67 静止结构 / Read the official TD-45 mesh, mistuning pattern and EO2 pressure."""

import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from nhp.fem.cyclic import match, trace
from research.full_annulus import td45
from research.mistuning.reduction import Sector
from research.sector_mesh.h20 import assemble_h20


def pressure(x, faces, samples, *, order=3, neighbors=4):
    """复压力的一致节点力 / Integrate −Nᵀ p (x_u × x_v) on outward Q8 faces."""
    if not isinstance(neighbors, (int, np.integer)) or not 1 <= neighbors <= len(samples):
        raise ValueError("Invalid number of pressure samples per quadrature point")
    if samples.ndim != 2 or samples.shape[1] != 5 or not np.isfinite(samples).all():
        raise ValueError("Expected finite [x,y,z,Re p,Im p] samples")
    q, w = np.polynomial.legendre.leggauss(order)
    uv = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
    n, du, dv = td45.shape(uv)
    points = n @ x[faces]
    area = np.cross(du @ x[faces], dv @ x[faces]) * np.outer(w, w).reshape(-1, 1)
    distances, indices = cKDTree(samples[:, :3]).query(points, k=list(range(1, neighbors + 1)))
    # IDW on the supplied point cloud. Exact matches must not mix in their neighbors.
    weights = np.maximum(distances, 1e-15) ** -2
    weights /= weights.sum(axis=-1, keepdims=True)
    p = samples[:, 3] + 1j * samples[:, 4]
    traction = -area * (weights * p[indices]).sum(axis=-1, keepdims=True)
    load = np.zeros_like(x, dtype=complex)
    np.add.at(load, faces, n.T @ traction)
    np.testing.assert_allclose(load.sum(0), traction.sum((0, 1)), atol=1e-11)
    np.testing.assert_allclose(
        np.cross(x, load).sum(0), np.cross(points, traction).sum((0, 1)), atol=1e-11
    )
    return load.ravel(), distances[..., 0]


def constraints(x, blade, disk, fixed, low, high):
    """旋转周期边与叶根绑定 / Eliminate the blade slave nodes before applying the tie."""
    rotation = td45.rotate(np.eye(3), td45.PITCH).T
    paired, distance = match(x, low, high, rotation)
    if distance.max() > 1e-9 or len(np.unique(paired)) != len(high):
        raise ValueError("Invalid periodic pairing")
    slave = np.unique(blade)
    _, _, face, _, weights = td45.project(x[slave], x[disk], weights=True)
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-13)
    rows = np.repeat(slave, 8)
    mapping = sparse.csr_matrix((weights.ravel(), (rows, disk[face].ravel())), (len(x), len(x)))
    tie = sparse.kron(mapping, np.eye(3), format="csr")
    t0, t1 = trace(len(x), np.union1d(fixed, slave), [(low, paired)], rotation)
    return t0 + tie @ t0, t1 + tie @ t1


def inputs(path=td45.DEFAULT):
    """不运行厂商程序 / Read TD-45 in SI units. All node and DOF indices are zero-based."""
    with Path(path).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != td45.ARCHIVE_SHA:
            raise ValueError("Expected the ANSYS 2025 R1 TD-45 archive")
        with ZipFile(source) as archive:

            def read(name):
                return td45.read_member(archive, name).decode("latin1").replace("\r", "")

            deck = read("sector_FE_model.dat")
            case = read("cyc_pre_mis_resp_analysis.dat")
            data = read("CFX_ExportResults_FT_10P_EO2.csv")

    pattern = re.findall(r"^kmist\(\d+,1\)\s*=\s*(.*)", case, re.M)
    delta = np.fromstring(",".join(s.rstrip(", ") for s in pattern), sep=",")
    if delta.shape != (td45.SECTORS,):
        raise ValueError("Incomplete blade stiffness pattern")
    labels, x, cells, faces = td45.read_mesh(deck, 1)
    np.testing.assert_array_equal(labels, np.arange(1, len(x) + 1))
    groups = tuple(
        td45.component(deck, name) for name in ("_FIXEDSU", "CYCLIC_M01L", "CYCLIC_M01H")
    )
    surface = deck.split("eblock,10,,,2280\n")[1].split("\n-1")[0].split("\n", 1)[1]
    panels = np.fromstring(surface, dtype=int, sep=" ").reshape(2280, 13)[:, 5:] - 1
    samples = np.loadtxt(data.split("[Data]")[1].strip().splitlines()[1:], delimiter=",")
    tip = 3 * td45.component(deck, "BLADETIP").item() + 2
    return x, cells - 1, [a - 1 for a in faces], groups, panels, samples, tip, delta


def sector(path=td45.DEFAULT, *, neighbors=4, order=3):
    """静止结构 / No centrifugal or aero feedback in the baseline."""
    x, cells, faces, groups, panels, samples, tip, delta = inputs(path)
    load, distances = pressure(x, panels, samples, neighbors=neighbors, order=order)
    print(
        f"Nearest pressure point [mm] p50/p95/max: {1e3 * np.percentile(distances, [50, 95, 100])}"
    )
    print(f"Resultant [N]: {load.reshape(-1, 3).sum(0)}")
    model = assemble(x, cells, faces, groups, load, tip)
    size = model.t0.shape[1]
    print(f"Free DOFs: {size} per sector, {len(delta) * size} in the ring")
    return model, delta


def assemble(x, cells, faces, groups, load, tip):
    """Assemble the two materials and periodic traces with a supplied pressure load."""
    t0, t1 = constraints(x, faces[0], faces[2], *groups)
    blade = assemble_h20(x, cells[:1140], young=220e9, density=7840)
    disk = assemble_h20(x, cells[1140:], young=220e9, density=7840)
    return Sector(blade.K + disk.K, blade.M + disk.M, blade.K, t0, t1, load, tip)
