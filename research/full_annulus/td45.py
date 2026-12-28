"""Rotor 67 实际网格核验 / Read-only geometry audit of the ANSYS 2025 R1 TD-45 ZIP."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

DEFAULT = Path(__file__).parent / "results" / "td45" / "td-45.zip"
ARCHIVE_SHA = "5e3fed944edb598a880132c6b5787527b8333fb97daa2ce133a9f8482efaaed5"
SECTORS = 22
PITCH = 2 * np.pi / SECTORS


def read_member(archive, name):
    """Read a unique TD-45 member by ZipInfo, including literal Windows separators."""
    target = "td-45/" + name
    matches = [i for i in archive.infolist() if i.filename.replace("\\", "/") == target]
    if not matches:
        raise KeyError(target)
    if len(matches) != 1:
        raise ValueError(f"Ambiguous archive member {target}")
    return archive.read(matches[0])


def read_mesh(deck, count):
    """只读固定版本的节点与连接表 / Parse numeric blocks without running MAPDL commands."""
    table = deck.split("nblock,3\n")[1].split("\n-1")[0].split("\n", 1)[1]
    nodes = np.fromstring(table, sep=" ").reshape(-1, 4)
    labels = nodes[:, 0].astype(int)
    if np.any(np.diff(labels) <= 0):
        raise ValueError("Expected distinct, increasing node labels")

    def blocks(marker, width, skip):
        for section in deck.split(marker)[1:]:
            size, _, data = section.split("\n-1", 1)[0].split("\n", 2)
            if width == 13 and int(size) == 2280:  # Exclude SURF154 pressure elements.
                continue
            ids = np.fromstring(data, dtype=int, sep=" ").reshape(int(size), width)
            yield ids[:, skip:]

    solid = np.vstack(list(blocks("eblock,19,solid,,", 31, 11)))
    faces = list(blocks("eblock,10,,,", 13, 5))
    # Both contact/target assignments appear. Keep one copy per physical surface.
    np.testing.assert_equal([len(f) for f in faces], [38, 38, 105, 105] * count)
    for first, second in zip(faces[::2], faces[1::2]):
        np.testing.assert_array_equal(first, second)
    for option in ("12,5", "2,2", "9,1"):  # Bonded, MPC, ignore initial offsets.
        np.testing.assert_equal(deck.count("keyo,cid," + option + " "), count)
    return labels, nodes[:, 1:], solid, faces


def component(deck, name):
    """扇区节点分组 / Map sector labels 1..n to zero-based indices."""
    match = re.search(rf"CMBLOCK,{name}\s*,NODE,\s*(\d+)\n[^\n]*\n", deck)
    size = int(match[1])
    return np.fromstring(deck[match.end() :], sep=" ", dtype=int, count=size) - 1


def rotate(xyz, angle):
    c, s = np.cos(angle), np.sin(angle)
    return xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def compare_ring(sector, full):
    """旋转全部扇区并验证连接顺序 / Verify node sharing and oriented connectivity."""
    labels, xyz, solid, faces = read_mesh(sector, 1)
    np.testing.assert_array_equal(labels, np.arange(1, len(labels) + 1))
    ids, ring, cells, patches = read_mesh(full, SECTORS)
    lo, hi = (component(sector, "CYCLIC_M01" + side) for side in "LH")
    cut, idx = cKDTree(xyz[hi]).query(rotate(xyz[lo], PITCH))
    np.testing.assert_array_equal(np.sort(idx), np.arange(len(hi)))

    tree = cKDTree(ring)
    dist, rows = tree.query(np.stack([rotate(xyz, i * PITCH) for i in range(SECTORS)]))
    if max(cut.max(), dist.max()) > 1e-9:
        raise ValueError("Periodic mismatch above 1 nm")
    np.testing.assert_array_equal(rows[:, hi[idx]], np.roll(rows[:, lo], -1, axis=0))
    hits = np.bincount(rows.ravel(), minlength=len(ids))
    np.testing.assert_equal(Counter(hits), {1: len(ids) - SECTORS * len(lo), 2: SECTORS * len(lo)})
    # Compare row multisets. Full-ring numbering is sparse and follows a different order.
    for local, target in ((solid, cells), (np.vstack(faces), np.vstack(patches))):
        mapped = ids[rows][:, local - 1].reshape(target.shape)
        if Counter(map(tuple, mapped.tolist())) != Counter(map(tuple, target.tolist())):
            raise ValueError("Rotated sector connectivity differs from full model")
    print(f"Sector: {len(labels)} nodes, {len(solid)} solids, {len(lo)} nodes per cut")
    print(
        f"Ring: {len(ids)} nodes, {len(cells)} solids, {sum(map(len, patches))} interface elements"
    )
    print(f"Max mismatch [m]: cut {cut.max():.3e}, ring {dist.max():.3e}")
    blade, disk = faces[0] - 1, faces[2] - 1
    np.testing.assert_array_equal(np.unique(blade), component(sector, "BLADE_INTERFACE"))
    return xyz, blade, disk


def shape(uv):
    """八节点面形函数与导数 / Q8 weights, corners first then midside nodes."""
    u, v = uv.T
    i = np.array([-1, 1, 1, -1])
    j = np.array([-1, -1, 1, 1])
    x, y = u[:, None] * i, v[:, None] * j
    a, b = 1 - u**2, 1 - v**2
    n = (1 + x) * (1 + y) * (x + y - 1) / 4
    du = i * (1 + y) * (2 * x + y) / 4
    dv = j * (1 + x) * (x + 2 * y) / 4
    return (
        np.c_[n, a * (1 - v) / 2, b * (1 + u) / 2, a * (1 + v) / 2, b * (1 - u) / 2],
        np.c_[du, -u * (1 - v), b / 2, -u * (1 + v), -b / 2],
        np.c_[dv, -a / 2, -v * (1 + u), a / 2, -v * (1 - u)],
    )


def surface(nodes, uv):
    """曲面坐标与两个切向量 / Physical map and tangents."""
    return tuple(np.einsum("ij,ijk->ik", w, nodes) for w in shape(uv))


def normal(du, dv):
    n = np.cross(du, dv)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def project(points, faces, *, weights=False):
    """逐面求法向投影 / Search every disk face for an interior stationary point."""
    x = np.repeat(points, len(faces), axis=0)
    nodes = np.tile(faces, (len(points), 1, 1))
    uv = np.zeros((len(x), 2))
    for _ in range(10):
        p, du, dv = surface(nodes, uv)
        jt = np.stack([du, dv], axis=1)
        step = np.linalg.solve(jt @ jt.transpose(0, 2, 1), jt @ (x - p)[:, :, None])
        uv = np.clip(uv + step[:, :, 0], -1.1, 1.1)  # Bound extrapolation during search.
    p, du, dv = surface(nodes, uv)
    n = normal(du, dv)
    gap = np.sum((x - p) * n, axis=1)
    error = np.linalg.norm(x - p - gap[:, None] * n, axis=1)
    valid = (np.abs(uv).max(axis=1) < 1) & (error < 1e-10)
    if not np.all(valid.reshape(len(points), -1).sum(axis=1) == 1):
        raise ValueError("Expected exactly one accepted normal projection per sample")
    result = n[valid], gap[valid], np.flatnonzero(valid) % len(faces), error[valid]
    if weights:
        return *result, shape(uv[valid])[0]
    return result


def check_interface(xyz, blade, disk):
    """几何偏差，不是工作间隙 / Nominal geometry before prestress and bonding."""
    x, y = xyz[np.unique(blade)], xyz[np.unique(disk)]
    dist, idx = cKDTree(y).query(x)
    print(f"Blade/disk: {len(blade)}/{len(disk)} faces, {len(x)}/{len(y)} nodes")
    print(
        f"Nearest nodes: {len(np.unique(idx))} distinct, min/max [mm] {1e3 * dist.min():.5f}/{1e3 * dist.max():.5f}"
    )
    n, gap, face, err = project(x, xyz[disk])
    radial = np.sum(n[:, :2] * x[:, :2], axis=1) / np.linalg.norm(x[:, :2], axis=1)
    if np.any(radial <= 0):
        raise ValueError("Expected outward disk normals")
    print(
        f"Projection: {len(face)} points on {len(np.unique(face))} disk faces, max tangent error {err.max():.3e} m"
    )
    print(f"Signed offsets [um], min/median/max: {1e6 * np.percentile(gap, [0, 50, 100])}")
    print(f"Negative/positive offsets: {sum(gap < 0)}/{sum(gap > 0)}")
    p, du, dv = surface(xyz[blade], np.zeros((len(blade), 2)))
    target, *_ = project(p, xyz[disk])
    cosine = np.sum(-normal(du, dv) * target, axis=1)
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    print(f"Opposing normal angles [deg], min/median/max: {np.percentile(angles, [0, 50, 100])}")


def check(path=DEFAULT):
    with Path(path).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the ANSYS 2025 R1 TD-45 archive")
        with ZipFile(source) as archive:
            sector = read_member(archive, "sector_FE_model.dat").decode("latin1")
            full = read_member(archive, "full_360_FE_model.dat").decode("latin1")
    check_interface(*compare_ring(sector, full))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT)
    check(parser.parse_args().file)
