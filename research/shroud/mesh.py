"""NDCSI4-2018 的指定输入 / Read numerical blocks only, never execute input decks."""

import hashlib
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).parent / "results"
REVISION = "cfa8da853e86cf47ac55d5d4d34b5b9080eb1c02"
BASE = f"https://raw.githubusercontent.com/jenovencio/NDCSI4-2018/{REVISION}/"
REFERENCE = "data/ansys_simple_blade_disc_files/"
INPUTS = {
    8: (
        "cases/case_1/simple_blade_disc.inp",
        "2c4b7877606e72f0af8eb49cde09d8201196cbebd4e5aeef66f4b824eeb6f132",
    ),
    144: (
        "cases/case_3/mesh_files/real_sector_course.dat",
        "1a05b140b4847cb575066a6e1b541ee48f7dc66c037f7716efdf30d7783d6a50",
    ),
    "H20": (
        REFERENCE + "simple_sector.dat",
        "ba294a1b870788ded4ffcc69316ae45606947df5db1a6da7d793626ef9032fd8",
    ),
}
for j, checksum in enumerate(
    (
        "4e94c281a79902162b286a06aa8a26ce9b8d6d54ae2552d4a89a05892d9103b6",
        "3b2243ea990de62b48c924e68a1387d37f3d56fb8ef37d87959335dabab11d32",
        "0e6ff6d714adbbc039ad5a04c392f4aa0a2d39c7cef8e91c97f873b9233a44f9",
        "8110e8c8d3cbab4a1f6671cfc0db0aa04f561377112b8e560eaf981efd6af2b4",
    )
):
    INPUTS[f"nd{j}"] = (REFERENCE + f"Frequency_harm_{j + 1}.txt", checksum)


def source(count, download):
    """仅下载缺失的输入 / Verify the exact public revision before parsing or caching."""
    name, sha = INPUTS[count]
    path = OUT / Path(name).name
    if download and not path.exists():
        with urlopen(BASE + name, timeout=60) as response:
            payload = response.read(9_000_000)
    else:
        payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError(f"Unexpected version of {path.name}")
    if download and not path.exists():
        OUT.mkdir(exist_ok=True)
        with path.open("xb") as out:
            out.write(payload)
    return payload.decode("latin1").splitlines()


def simple(download=False):
    """8 叶简化模型 / H8 nodes in m. Use faces to identify the two distinct interfaces."""
    rows = source(8, download)
    blocks = {}
    for j, row in enumerate(rows):
        if row.startswith(("*NODE,", "*ELEMENT,")):
            end = next(i for i in range(j + 1, len(rows)) if rows[i].startswith("*"))
            name = row.split("=")[-1].strip()
            blocks[name] = np.loadtxt(StringIO("\n".join(rows[j + 1 : end])), delimiter=",")
    coordinates = blocks.pop("All")
    np.testing.assert_array_equal(coordinates[:, 0], np.arange(1, 573))
    cells = blocks.pop("SOLID_1_1_SOLID_ELSET")[:, 1:].astype(int) - 1
    groups = {
        key.removesuffix("_ELSET"): np.unique(a[:, 1:]).astype(int) - 1 for key, a in blocks.items()
    }
    return coordinates[:, 1:], cells, groups


def apdl(key, download=False):
    """指定版本的 APDL / mm. Read NBLOCK to -1, not to its estimate."""
    width, count = {144: (21, 43783), "H20": (31, 1973)}[key]
    rows = source(key, download)
    groups = {}
    bodies = []
    for j, row in enumerate(rows):
        if row.startswith("nblock,"):
            nodes = np.loadtxt(rows[j + 2 : rows.index("-1", j + 2)])
        if row.startswith("eblock,"):
            size = int(row.split(",")[-1])
            data = np.fromstring(" ".join(rows[j + 2 : j + 2 + 2 * size]), dtype=int, sep=" ")
            bodies.append(data.reshape(size, width)[:, 11:] - 1)
        if row.startswith("CMBLOCK,"):
            size = int(row.split(",")[-1])
            data = np.fromstring(
                " ".join(rows[j + 2 : j + 2 + (size + 7) // 8]), dtype=int, sep=" "
            )
            groups[row.split(",")[1].strip()] = data.reshape(size) - 1
    np.testing.assert_array_equal(nodes[:, 0], np.arange(1, count + 1))
    np.testing.assert_array_equal(np.unique(np.vstack(bodies)), np.arange(len(nodes)))
    return nodes[:, 1:], bodies, groups


def match(x, low, high, rotation):
    """几何最近邻，仅供审核 / Check uniqueness and distance before imposing any constraint."""
    distance, indices = cKDTree(x[high]).query(x[low] @ rotation.T)
    return high[indices], distance
