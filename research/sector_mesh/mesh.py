"""NDCSI4 研究用网格 / H20 archive and 144-sector mesh; cache shared with H8."""

from pathlib import Path

import numpy as np

from nhp.models import ndcsi4

OUT = Path(__file__).parent / "results"
REFERENCE = "data/ansys_simple_blade_disc_files/"
INPUTS = {
    8: ndcsi4.H8,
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
    return ndcsi4.read_input(INPUTS[count], OUT, download)


def simple(download=False):
    return ndcsi4.simple(OUT, download)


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
