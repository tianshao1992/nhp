"""Academic Rotor 18 扇区整盘 / Tuned, stationary linear check on public T4 data."""

import argparse
import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist

from nhp.fem.cyclic import blocks, cyclic, ring
from research.full_annulus.assembly import interface, tetrahedra

SECTORS = 18
PITCH = 2 * np.pi / SECTORS
BUNDLE = "Codesupdated-20220411T102039Z-001.zip"
URL = f"https://zenodo.org/api/records/5985624/files/{BUNDLE}/content"
DEFAULT = Path(__file__).parent / "results" / "academic" / BUNDLE
ARCHIVE_SHA = "256160a5b1261aae79894573489ebf60f24815f79b733a8daade34410aba68e9"
MESH_SHA = "efc626338131b2f8df7d76e98c3c0bd6b7a6393a5ff8c6281eb4e1972f1d5614"


@dataclass
class Sector:
    """原始节点标签 labels[i]。All other indices are zero-based, contiguous."""

    labels: np.ndarray
    x: np.ndarray
    cells: np.ndarray
    fixed: np.ndarray
    left: np.ndarray
    right: np.ndarray
    load: int
    probe: int


def read_sector(path=DEFAULT):
    """读取固定版本的纯数值表 / Read either the Zenodo ZIP or the Dryad workbook."""
    path = Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == ARCHIVE_SHA:
        with ZipFile(BytesIO(raw)) as archive:
            raw = archive.read("Codesupdated/Blade.xlsx")
    if hashlib.sha256(raw).hexdigest() != MESH_SHA:
        raise ValueError("Unexpected revision of Blade.xlsx or its Zenodo archive")

    # Only this pinned workbook has the assumed dense numeric cells and sheet order.
    with ZipFile(BytesIO(raw)) as book:
        sheets = ElementTree.fromstring(book.read("xl/workbook.xml")).find("{*}sheets")
        data = {}
        for i, sheet in enumerate(sheets, 1):
            if sheet.get("name") in {"serep", "nd_data", "Blade_full"}:
                continue
            xml = ElementTree.fromstring(book.read(f"xl/worksheets/sheet{i}.xml"))
            rows = [
                [float(v.text) for v in row.findall(".//{*}v")] for row in xml.findall(".//{*}row")
            ]
            data[sheet.get("name")] = np.array(rows)

    # 12 unused IDs have zero DOFs. Check both numbering tables before compacting.
    dofs = data["nodes_dofs"].astype(int)
    labels = dofs[:, 0]
    np.testing.assert_array_equal(data["node_dof"][labels - 1], dofs)
    np.testing.assert_array_equal(dofs[:, 1:].ravel(), np.arange(1, 3 * len(labels) + 1))
    xyz = data["Node_coord"][labels - 1]
    np.testing.assert_array_equal(xyz[:, 0], labels)

    def indices(table):
        numbers = data[table].astype(int)
        if table == "ele_node":
            numbers = numbers[:, 1:]
        idx = np.searchsorted(labels, numbers)
        np.testing.assert_array_equal(labels[idx], numbers)
        return idx.squeeze()

    cells = indices("ele_node")
    np.testing.assert_array_equal(np.unique(cells), np.arange(len(labels)))
    return Sector(
        labels,
        xyz[:, 1:],
        cells,
        indices("fixed_node"),
        indices("left_edge"),
        indices("right_edge"),
        int(indices("load")),
        int(indices("disp_node")),
    )


def make_blocks(mesh, sector, reverse=False, *, report=False):
    """反向交换主从面并反转扇区编号 / Reverse both interpolation and sector order."""
    master, slave, angle = mesh.left, mesh.right, PITCH
    if reverse:
        master, slave, angle = slave, master, -angle
    free, t0, t1 = interface(mesh.x, mesh.cells, mesh.fixed, master, slave, angle, report=report)
    return free, blocks(sector.M, t0, t1), blocks(sector.K, t0, t1)


def check(mesh, order=2):
    """线性整盘与节径交叉验证 / Compare assembled and cyclic operators, then modes."""
    x = mesh.x
    c, s = np.cos(PITCH), np.sin(PITCH)
    rotated = x[mesh.left] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    dist = cdist(rotated, x[mesh.right])
    print(f"Sector: {len(x)} nodes, {len(mesh.cells)} tetrahedra, {len(mesh.fixed)} fixed")
    print(
        f"Cut mismatch [mm]: by row {1e3 * dist.diagonal().max():.4f}, "
        f"nearest {1e3 * dist.min(axis=1).max():.4f}"
    )
    sector = tetrahedra(x, mesh.cells, young=210e9, poisson=0.3, density=7800.0)
    mass = sector.M.sum() / 3
    print(f"Mass: sector {mass:.6f} kg, annulus {SECTORS * mass:.6f} kg")

    for reverse in (False, True):
        free, m, k = make_blocks(mesh, sector, reverse, report=True)
        phase = (-1 if reverse else 1) * order * PITCH
        mh, kh = cyclic(*m, phase), cyclic(*k, phase)
        if not reverse:
            print(
                f"Equations: {len(x) * 3} -> {mh.shape[0]} per sector -> "
                f"{SECTORS * mh.shape[0]} for the full ring"
            )
            for node in (mesh.load, mesh.probe):
                pos = np.flatnonzero(free == node).item()
                print(f"Node {mesh.labels[node]}: xyz DOFs {3 * pos + np.arange(3)} (sector 0)")
            # Assemble the complete sparse system, one matrix at a time. Test a travelling wave.
            wave = np.exp(-1j * phase * np.arange(SECTORS))
            v = np.random.default_rng(0).normal(size=mh.shape[0])
            for name, pair, ah in (("M", m, mh), ("K", k, kh)):
                full = ring(*pair, SECTORS)
                y = np.kron(wave, ah @ v)
                err = np.linalg.norm(full @ np.kron(wave, v) - y) / np.linalg.norm(y)
                print(f"{name}: nnz {full.nnz}, cyclic action relative error {err:.2e}")
                if not err < 1e-11:
                    raise ValueError("Full and cyclic actions disagree")
                del full

        lam, modes = eigsh(kh, M=mh, k=4, sigma=0.0, v0=np.ones(len(free) * 3))
        kv = kh @ modes
        rel = np.linalg.norm(kv - (mh @ modes) * lam, axis=0) / np.linalg.norm(kv, axis=0)
        if not (np.all(lam > 0) and rel.max() < 1e-6):
            raise ValueError("Unexpected eigenpair or residual")
        print(
            f"Order {order}, reverse={reverse}, Hz {np.sqrt(np.sort(lam)) / (2 * np.pi)}, "
            f"max modal residual {rel.max():.2e}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path, default=DEFAULT)
    source.add_argument("--download", action="store_true", help="Fetch the pinned public ZIP")
    parser.add_argument("--order", type=int, default=2, choices=range(SECTORS // 2 + 1))
    args = parser.parse_args()
    if args.download and not DEFAULT.exists():
        with urlopen(URL, timeout=60) as response:
            payload = response.read(300000)
        if hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA:
            raise ValueError("Download verification failed")
        DEFAULT.parent.mkdir(parents=True, exist_ok=True)
        with DEFAULT.open("xb") as output:
            output.write(payload)
    if not args.file.is_file():
        parser.error("Use --file or --download to provide the pinned Academic Rotor data")
    check(read_sector(args.file), args.order)
