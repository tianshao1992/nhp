"""航空燃机离心叶轮 / Read-only ANSYS TD-13 (2025 R1). No APDL execution."""

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

DATA = Path(__file__).resolve().parent / "results" / "impeller" / "td-13.zip"
URL = "https://ansyshelp.ansys.com/public/Views/Secured/Doc_Assets/v251/MAPDL_showcase/td-13.zip"
SHA256 = "df8a67b1e9bb179827440fb20675abe52e2e7f9f6a5eafec67b03fd8913450e9"
SECTORS = 13
PITCH = 2 * np.pi / SECTORS
# Units N, mm, s, tonne. 两部件共用同种材料，材料编号随网格变化。
E, NU, RHO, ALPHA = 200_000.0, 0.3, 7.85e-9, 1.2e-5


@dataclass(frozen=True)
class Mesh:
    """Zero-based node indices. Preserve ANSYS material and pressure element type IDs."""

    xyz: np.ndarray
    tetra: np.ndarray
    material: np.ndarray
    fixed: np.ndarray
    low: np.ndarray
    high: np.ndarray
    shroud: np.ndarray
    impeller: np.ndarray
    pressure: np.ndarray
    pressure_type: np.ndarray
    probes: np.ndarray


def reference(case="free", *, full=False):
    """§13.7 厂商公布值 Hz。Ordered frequencies, including doublets, not nodal diameters."""
    # Each row has 10 modes, sector first and independent 360° model second.
    rows = {
        "free": (
            [1710.1, 1983.8, 1983.8, 2823.0, 2898.2, 2898.2, 4152.4, 4152.4, 5373.1, 5373.1],
            [1710.3, 1983.9, 1984.0, 2822.2, 2897.8, 2898.2, 4152.2, 4152.4, 5373.5, 5373.9],
        ),
        "linear": (
            [1710.7, 2042.9, 2042.9, 2858.4, 2989.8, 2989.8, 4266.0, 4266.0, 5504.6, 5504.6],
            [1710.9, 2043.0, 2043.1, 2857.5, 2989.5, 2989.9, 4266.1, 4266.4, 5505.3, 5505.8],
        ),
        "nonlinear": (
            [1707.3, 2204.7, 2204.7, 2947.5, 3239.3, 3239.3, 4567.7, 4567.7, 5846.5, 5846.5],
            [1707.7, 2205.1, 2205.2, 2947.0, 3239.5, 3239.9, 4568.3, 4568.5, 5847.6, 5848.1],
        ),
    }
    return np.array(rows[case][int(full)])


def uy_2920(case="free", *, full=False):
    """§13.7 十三个测点 2920 Hz 的 UY 幅值。Direct harmonic, excluding modal superposition."""
    if case == "free":
        ring = [6.58, 6.57, 6.56, 6.57, 6.58, 6.58, 6.58, 6.57, 6.57, 6.56, 6.57, 6.58, 6.58]
        sector = 6.73
    elif case == "nonlinear":
        ring = [
            11.13,
            11.14,
            11.14,
            11.14,
            11.14,
            11.13,
            11.13,
            11.13,
            11.14,
            11.13,
            11.13,
            11.13,
            11.13,
        ]
        sector = 11.15
    else:
        raise ValueError("No published direct harmonic response for this case")
    return np.array(ring) if full else np.full(SECTORS, sector)


def rotate(xyz, angle=PITCH):
    """Right-hand rotation about global +Y, coordinates stored by row."""
    c, s = np.cos(angle), np.sin(angle)
    return xyz @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _triangles(nodes):
    # Degenerate Q8 [i,j,k,k,ij,jk,k,ki] -> T6. 保留原始法向。
    if not np.all(nodes[:, [3, 6]] == nodes[:, 2:3]):
        raise ValueError("Expected collapsed triangular faces")
    return nodes[:, [0, 1, 2, 4, 5, 7]] - 1


def _blocks(deck):
    """TD-13 固定格式。Adjacent negative numbers in NBLOCK require fixed-width reads."""
    start = deck.index(b"(3i8,6e20.13)\n") + len(b"(3i8,6e20.13)\n")
    end = deck.index(b"N,R5.3,LOC", start)
    nodes = np.frombuffer(deck[start:end], dtype="S8,S16,(3,)S20,S1")
    if not np.array_equal(nodes["f0"].astype(int), np.arange(1, len(nodes) + 1)):
        raise ValueError("TD-13 node numbering has changed")
    header = deck.index(b"EBLOCK,19,SOLID,", end)
    start = deck.index(b"(19i8)\n", header) + len(b"(19i8)\n")
    end = deck.index(b"      -1\n", start)
    block = deck[start:end]
    # Each element has 19 i8 fields. Only T10 has a 2-field continuation line.
    count = int(deck[header : deck.index(b"\n", header)].split(b",")[-1])
    solids = block.count(b"\n") - count
    split = solids * ((19 * 8 + 1) + (2 * 8 + 1))
    # The exact count avoids repeated allocation for the 5.4 million full-ring integers.
    volume = np.fromstring(block[:split], int, count=solids * 21, sep=" ").reshape(solids, 21)
    interfaces = np.fromstring(block[split:], int, count=(count - solids) * 19, sep=" ").reshape(
        count - solids, 19
    )
    if np.any(volume[:, 8] != 10) or np.any(interfaces[:, 8] != 8):
        raise ValueError("Expected T10 solids followed by Q8 contact/target elements")
    return nodes["f2"].astype(float), volume, interfaces


def _periodic(deck):
    """CYCLIC_XREF_N 给出双向表。Positive second ID denotes low -> high."""
    matches = re.findall(rb"\*SET,CYCLIC_XREF_N\(.*?\),\s*(-?\d+)\.", deck)
    ids = np.array(matches, int).reshape(-1, 2)
    low, high = ids[ids[:, 1] > 0].T - 1
    if not np.array_equal(np.sort(np.r_[low, high]), ids[:, 0] - 1):
        raise ValueError("Incomplete periodic map")
    if not np.array_equal(ids[np.searchsorted(ids[:, 0], high + 1), 1], -(low + 1)):
        raise ValueError("Nonreciprocal periodic map")
    return low, high


def read(path=DATA, *, full=False, download=False):
    """Return the sector or the independently meshed ring. Read numeric blocks only."""
    path = Path(path)
    if download and not path.exists():
        with urlopen(URL, timeout=90) as source:
            data = source.read(18_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected TD-13 download")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected ANSYS TD-13 2025 R1 archive")
        with ZipFile(stream) as archive:
            names = {n.replace("\\", "/").split("/")[-1]: n for n in archive.namelist()}
            deck = archive.read(names["full_model.cdb" if full else "sector_model.cdb"])
            surf = archive.read(
                names["surf154_gen_full_360_degree.dat" if full else "surf154_gen.dat"]
            )
            loads = archive.read(
                names["full_model_harmonic.dat" if full else "cyclic_model_harmonic.dat"]
            )

    xyz, volume, faces = _blocks(deck)
    tetra = volume[:, 11:] - 1
    material = volume[:, 0].copy()
    fixed = np.array(re.findall(rb"\nD,\s*(\d+),U[XYZ]", deck), int).reshape(-1, 3) - 1
    if not np.all(fixed == fixed[:, :1]):
        raise ValueError("Expected three fixed translations at each support node")
    low, high = _periodic(deck)
    # Contact and target roles are reversed in a second pair. Retain each face once.
    contacts = _triangles(faces[faces[:, 7] == 0, 11:])
    targets = _triangles(faces[faces[:, 7] == 9, 11:])
    distinct = set(map(tuple, contacts))
    if not len(distinct) == len(contacts) == len(targets) or distinct != set(map(tuple, targets)):
        raise ValueError("Inconsistent symmetric contact faces")
    is_shroud = np.zeros(len(xyz), bool)
    is_shroud[tetra[material > 13 if full else material == 1]] = True
    on_shroud = is_shroud[contacts[:, 0]]
    pressure = np.vstack(
        [
            np.fromstring(block, int, sep=" ").reshape(-1, 13)
            for block in re.findall(rb"\(15i8\)\n(.*?)\n-1", surf, re.S)
        ]
    )
    probes = np.array(re.findall(rb"\nn\d+\s*=\s*(\d+)", loads), int) - 1
    return Mesh(
        xyz,
        tetra,
        material,
        fixed[:, 0],
        low,
        high,
        contacts[on_shroud],
        contacts[~on_shroud],
        _triangles(pressure[:, 5:]),
        pressure[:, 1],
        probes,
    )


def _gradient(p):
    """二次单形，以 L2, … 为独立坐标。T6 and SOLID187 edge order."""
    dim = len(p) - 1
    dL = np.vstack((-np.ones(dim), np.eye(dim)))
    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    a, b = np.array(edges[: 3 if dim == 2 else 6]).T
    return np.vstack(((4 * p[:, None] - 1) * dL, 4 * (dL[a] * p[b, None] + dL[b] * p[a, None])))


def volumes(mesh):
    """Cubic-exact T10 signed volume [mm³]. Check Jacobian at the five quadrature points."""
    points = np.vstack((np.full(4, 0.25), np.eye(4) / 3 + 1 / 6))
    xyz = mesh.xyz[mesh.tetra]
    result = np.zeros(len(xyz))
    for p, w in zip(points, [-0.8] + [0.45] * 4, strict=True):
        det = np.linalg.det(_gradient(p).T @ xyz)
        if not np.isfinite(det).all() or np.any(det <= 0):
            raise ValueError("Nonpositive or invalid sampled T10 Jacobian")
        result += w * det / 6
    return result


def resultant(mesh, pressure=20.0):
    """Assume inward uniform pressure [MPa]. Three-point T6 surface integral in N."""
    result = np.zeros(3)
    xyz = mesh.xyz[mesh.pressure]
    for p in np.eye(3) / 2 + 1 / 6:
        du, dv = (_gradient(p).T @ xyz).transpose(1, 0, 2)
        result -= pressure * np.cross(du, dv).sum(0) / 6
    return result


def check(sector, ring):
    """两套独立网格只比较可观测量。Geometric checks only, no FE solves."""
    if not len(sector.low) or len(ring.low):
        raise ValueError("Expected sector then ring")
    cut = np.linalg.norm(rotate(sector.xyz[sector.low]) - sector.xyz[sector.high], axis=1)
    probe = sector.xyz[sector.probes.item()]
    locations = [rotate(probe, i * PITCH) for i in range(1, SECTORS + 1)]
    error = np.linalg.norm(ring.xyz[ring.probes] - locations, axis=1)
    if cut.max() > 0.01 or error.max() > 1e-6:
        raise ValueError("Unexpected periodic or probe mismatch")
    if not np.array_equal(np.isin(sector.low, sector.fixed), np.isin(sector.high, sector.fixed)):
        raise ValueError("Incompatible periodic supports")
    print("Cut pairs, max offset [mm], max probe mismatch [mm]", len(cut), cut.max(), error.max())
    v = []
    for mesh in (sector, ring):
        v.append(volumes(mesh).sum())
        shared = len(set(map(tuple, mesh.impeller)) & set(map(tuple, mesh.pressure)))
        print(
            "Nodes, fixed, solids, shroud, impeller, pressure, shared faces",
            len(mesh.xyz),
            len(mesh.fixed),
            len(mesh.tetra),
            len(mesh.shroud),
            len(mesh.impeller),
            len(mesh.pressure),
            shared,
        )
        print(
            "Volume [mm^3], mass [kg], pressure resultant [N]",
            v[-1],
            v[-1] * RHO * 1000,
            resultant(mesh),
        )
    mismatch = SECTORS * v[0] / v[1] - 1
    if abs(mismatch) > 1e-5:
        raise ValueError("Volume mismatch above 10 ppm")
    print("Volume mismatch [ppm]", 1e6 * mismatch)
    for case in ("free", "linear", "nonlinear"):
        full = reference(case, full=True)
        print(
            case,
            "published max sector/ring frequency difference [%]",
            100 * np.max(abs(reference(case) - full) / full),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    check(read(args.file, download=args.download), read(args.file, full=True))
