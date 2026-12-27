"""NDCSI4-2018 八叶盘 / Shared open H8 model and tied-interface frequency checks.

All coordinates are in metres. The caller chooses the local cache. The pinned
input is parsed as numeric blocks and is never passed to an external solver.
"""

import hashlib
from io import StringIO
from math import pi
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.spatial.transform import Rotation

from nhp.fem import assemble_h8
from nhp.fem.cyclic import blocks, cyclic, jump, match
from nhp.fem.cyclic import trace as periodic_trace

FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
PITCH = pi / 4
ROT = Rotation.from_rotvec([0, 0, -PITCH]).as_matrix()
_C, _S = np.cos(PITCH / 2), np.sin(PITCH / 2)
FRAME = np.array([[_C, -_S, 0], [_S, _C, 0], [0, 0, 1]])
REVISION = "cfa8da853e86cf47ac55d5d4d34b5b9080eb1c02"
BASE = f"https://raw.githubusercontent.com/jenovencio/NDCSI4-2018/{REVISION}/"
H8 = (
    "cases/case_1/simple_blade_disc.inp",
    "2c4b7877606e72f0af8eb49cde09d8201196cbebd4e5aeef66f4b824eeb6f132",
)


def read_input(spec, cache, download):
    """Check the pinned digest before parsing an existing file or saving a download."""
    name, sha = spec
    path = Path(cache) / Path(name).name
    if download and not path.exists():
        with urlopen(BASE + name, timeout=60) as response:
            payload = response.read(9_000_000)
    else:
        payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError(f"Unexpected version of {path.name}")
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(payload)
    return payload.decode("latin1").splitlines()


def simple(cache, download=False):
    """8 叶简化模型 / H8 nodes in m. Use faces to identify the two distinct interfaces."""
    rows = read_input(H8, cache, download)
    tables = {}
    for j, row in enumerate(rows):
        if row.startswith(("*NODE,", "*ELEMENT,")):
            end = next(i for i in range(j + 1, len(rows)) if rows[i].startswith("*"))
            name = row.split("=")[-1].strip()
            tables[name] = np.loadtxt(StringIO("\n".join(rows[j + 1 : end])), delimiter=",")
    coordinates = tables.pop("All")
    np.testing.assert_array_equal(coordinates[:, 0], np.arange(1, 573))
    cells = tables.pop("SOLID_1_1_SOLID_ELSET")[:, 1:].astype(int) - 1
    groups = {
        key.removesuffix("_ELSET"): np.unique(a[:, 1:]).astype(int) - 1 for key, a in tables.items()
    }
    return coordinates[:, 1:], cells, groups


def assemble(x, cells, *, backend="skfem", device=None):
    """NDCSI4 H8 material in SI units, consistent mass."""
    return assemble_h8(
        x, cells, young=210e9, poisson=0.3, density=7860.0, backend=backend, device=device
    )


def patch(x, cells, side, *, split=1):
    """每个平面四边形的面积均分给四角 / Lump the refined 3×3 face onto its nodes."""
    faces = cells[:, FACES].reshape(-1, 4)
    faces = faces[np.isin(faces, side).all(axis=1)]
    if len(faces) != (3 * split) ** 2 or len(side) != (3 * split + 1) ** 2:
        raise ValueError("Expected a uniformly subdivided 3 by 3 H8 shroud face")
    a, b, c, d = x[faces].transpose(1, 0, 2)
    areas = 0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=1)
    nodal = np.bincount(faces.ravel(), weights=np.repeat(areas / 4, 4), minlength=len(x))
    if not (np.all(areas > 0) and np.all(nodal[side] > 0)):
        raise ValueError("Degenerate or incomplete shroud surface")
    return faces, nodal[side]


def connections(x, groups):
    """LOW → HIGH. Rebuild pairs instead of relying on the published contact table."""
    pairs = []
    for name in ("", "TOP_"):
        low = groups[name + "LOW"]
        other = groups[name + "HIGH"]
        high, error = match(x, low, other, ROT)
        if len(low) != len(other) or np.unique(high).size != len(low) or error.max() > 5e-9:
            raise ValueError("Expected matching faces within 5 nm")
        pairs.append((low, high))
    return pairs


def trace(n, fixed, pairs):
    """盘切面连续，刚接极限另加叶冠约束 / Use the signed sector rotation."""
    return periodic_trace(n, fixed, pairs, ROT)


def shroud_map(n, pair, phase):
    """方向依次为压紧、径向、轴向 / Compression then radial and axial tangents."""
    return jump(n, pair, phase, ROT, FRAME)


def spectrum(x, fe, groups, *, tied, count=4, orders=5):
    """每个节径独立求解。Tied shrouds are an ideal upper stiffness limit."""
    pairs = connections(x, groups)
    frequencies = np.empty((orders, count))
    t0, t1 = trace(len(x), groups["DIRICHLET"], pairs if tied else pairs[:1])
    m, k = (blocks(a, t0, t1) for a in (fe.M, fe.K))
    for nd in range(orders):
        phase = nd * PITCH
        a, b = cyclic(*k, phase), cyclic(*m, phase)
        lam, v = eigsh(a, M=b, k=count, sigma=0, v0=np.random.default_rng(10).random(a.shape[0]))
        kv = a @ v
        error = np.linalg.norm(kv - (b @ v) * lam, axis=0) / np.linalg.norm(kv, axis=0)
        if not (np.all(lam > 0) and max(error) < 1e-7):
            raise ArithmeticError("Unreliable eigenpairs")
        frequencies[nd] = np.sqrt(np.sort(lam)) / (2 * pi)
        if tied:
            mismatch = shroud_map(len(x), pairs[1], phase) @ (t0 + np.exp(-1j * phase) * t1)
            if sparse.linalg.norm(mismatch) > 1e-12:
                raise ArithmeticError("Tied shroud mismatch")
    return frequencies
