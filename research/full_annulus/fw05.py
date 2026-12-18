"""FW05 叶轮网格 / Assemble all twelve CalculiX C3D20R sectors. Geometry only."""

import argparse
import hashlib
from io import StringIO
from itertools import product
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).parent / "results" / "fw05"
SOURCE = "https://raw.githubusercontent.com/calculix/examples/a079253398c05f96b019e8c07ce076e370ddeb75/cgx/turbine"
FILES = {
    "latim.fbd": "32d2a3ec65b759338b1261997e5c8f6a4ea979e5f67f85dc8e64d568928cb0c6",
    "latim.inp": "8d5d41db510ba9d2fce84a30f8143fe851bac462e250e2535873505c593900a0",
    "mesh.fbl": "77f6ebcbcbdf5212ba3d70fc76371dbb651dc6067c72117b3fe7547b58cc9750",
    "send.fbl": "315b59aed6e48d9420d63f825a06f486f93aacc15bcf21db4a79f7c6a50a51d8",
}
# 每行依次为四个外向角点和四条边的中点。Eight-node faces in outward order.
FACES = np.array(
    [
        [3, 2, 1, 0, 10, 9, 8, 11],
        [4, 5, 6, 7, 12, 13, 14, 15],
        [0, 1, 5, 4, 8, 17, 12, 16],
        [1, 2, 6, 5, 9, 18, 13, 17],
        [2, 3, 7, 6, 10, 19, 14, 18],
        [3, 0, 4, 7, 11, 16, 15, 19],
    ]
)


def download():
    """只下载并校验输入，不运行外部程序。Run cgx -bg send.fbl separately."""
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        path = ROOT / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected revision: {path}")
        if not path.exists():
            path.write_bytes(data)
    print(f"Run cgx -bg send.fbl in {ROOT}")


def read_sector(folder):
    """CGX 导出编号从 1 开始，返回零起始索引。Coordinates in mm."""
    text = (folder / "all.msh").read_text()
    nodes, cells = text.split("*ELEMENT, TYPE=C3D20R, ELSET=Eall")
    nodes = np.loadtxt(StringIO(nodes), delimiter=",", skiprows=1)
    cells = np.fromstring(cells.replace(",", " "), dtype=int, sep=" ").reshape(-1, 21)
    np.testing.assert_array_equal(nodes[:, 0], np.arange(1, len(nodes) + 1))
    np.testing.assert_array_equal(np.unique(cells[:, 1:]), nodes[:, 0])

    def boundary(name):
        return np.loadtxt(folder / name, delimiter=",", comments="*", usecols=0, dtype=int) - 1

    return nodes[:, 1:], cells[:, 1:] - 1, boundary("CYC1.nam"), boundary("CYC2.nam")


def groups(size, i, j):
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(size, size))
    return connected_components(graph, directed=False)


def assemble(x, cells, left, right, n=12):
    """仅合并声明的周期面。Identify node copies using the cyclic seam graph."""
    step = Rotation.from_euler("x", -360 / n, degrees=True)
    distances, neighbours = cKDTree(x[right]).query(step.apply(x[left]), k=2)
    gap, order = distances[:, 0], neighbours[:, 0]
    if len(np.unique(order)) != len(right) or len(left) != len(right):
        raise ValueError("Expected bijective FW05 seam matching")
    ratio = np.max(gap / distances[:, 1])
    if not ratio < 0.1 or gap.max() > 0.025:
        raise ValueError("Ambiguous or too distant FW05 seam neighbours")
    print(f"Max first/second neighbour distance ratio: {ratio:.6f}")
    axis = np.intersect1d(left, right)
    np.testing.assert_allclose(x[axis, 1:], 0, atol=1e-9)
    print(f"Sector: {len(x)} nodes, {len(cells)} elements, {len(order)} pairs, {len(axis)} on axis")
    print(f"Seam mismatch [mm]: median {np.median(gap):.7g}, max {gap.max():.7g}")

    # CYC1(s+1) 对应 CYC2(s)。The wraparound also identifies all axis copies.
    row = np.arange(n * len(x)).reshape(n, len(x))
    i = np.roll(row, -1, axis=0)[:, left].ravel()
    j = row[:, right[order]].ravel()
    count, ids = groups(row.size, i, j)
    if count != n * (len(x) - len(left)) + len(axis):
        raise ValueError("Unexpected node count after merging")
    pos = np.vstack([(step**k).apply(x) for k in range(n)])
    nodes = np.zeros((count, 3))
    np.add.at(nodes, ids, pos)
    nodes /= np.bincount(ids)[:, None]
    print(f"Max node adjustment [mm]: {np.linalg.norm(pos - nodes[ids], axis=1).max():.7g}")

    mapping = ids.reshape(row.shape)
    ring = mapping[:, cells].reshape(-1, 20)
    if np.any(np.diff(np.sort(ring, axis=1), axis=1) == 0):
        raise ValueError("Collapsed element")
    components, _ = groups(count, np.repeat(ring[:, 0], 19), ring[:, 1:].ravel())
    if components != 1:
        raise ValueError("Disconnected wheel")
    print(f"Full ring: {count} nodes, {len(ring)} C3D20R, {components} component")
    return nodes, ring, mapping, gap


def exterior(cells, seam_nodes):
    """共享面逐一核对八个节点。Check that no periodic face remains exposed."""
    faces = cells[:, FACES].reshape(-1, 8)
    _, idx, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_counts=True, return_index=True
    )
    free = idx[counts == 1]
    if counts.max() > 2 or np.isin(faces[free], seam_nodes).all(axis=1).any():
        raise ValueError("Non-manifold face or open periodic seam")
    print(f"Exterior faces: {len(free)}, paired interfaces: {np.count_nonzero(counts == 2)}")
    return faces[free], free // len(FACES)


def check_jacobians(x, cells):
    """C3D20R 减缩积分点 / Check det(dx/dξ) at all 2×2×2 Gauss points."""
    a = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]])
    corners = np.vstack((a, a * [1, 1, -1]))
    edges = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ]
    mids = corners[edges].mean(axis=1)

    def shape(q):
        p = np.prod(1 + corners * q, axis=1) * (corners @ q - 2) / 8
        e = np.where(mids == 0, 1 - q * q, 1 + mids * q)
        return np.r_[p, np.prod(e, axis=1) / 4]

    # 复步求形函数梯度。The reference element must reproduce the identity.
    det = []
    for point in product([-1 / np.sqrt(3), 1 / np.sqrt(3)], repeat=3):
        grad = np.stack([shape(point + 1e-25j * v).imag / 1e-25 for v in np.eye(3)])
        np.testing.assert_allclose(grad @ np.vstack((corners, mids)), np.eye(3), atol=1e-14)
        det.append(np.linalg.det(grad @ x[cells]))
    det = np.array(det)
    if not np.isfinite(det).all() or det.min() <= 0:
        raise ValueError("Invalid mapping at a Gauss point")
    print(f"{det.size} Gauss points, min det J {det.min():.8g} mm^3, volume {det.sum():.9g} mm^3")
    return det


def plot(x, cells, faces, owners, filename):
    """外表面正交投影，突出一个扇区。Orthographic view of the assembled mesh."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    eye = np.array([1.0, -0.85, 0.55])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    xyz = (x @ np.array([right, np.cross(eye, right), eye]).T)[faces]
    normal = np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # 背面剔除和由远及近排序。Draw dark edges through the actual midside nodes.
    order = np.argsort(xyz[:, :4, 2].mean(axis=1))
    order = order[normal[order, 2] > 0]
    light = np.clip(normal[order] @ [-0.35, 0.50, 0.79], 0, 1)
    selected = owners[order] < len(cells) // 12
    color = np.where(selected[:, None], [1.0, 0.65, 0.24], [0.42, 0.77, 0.85])
    color *= 0.48 + 0.52 * light[:, None]
    polygons = xyz[order][:, [0, 4, 1, 5, 2, 6, 3, 7], :2]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.add_collection(
        PolyCollection(polygons, facecolors=color, edgecolors="#16374b", linewidths=0.22)
    )
    ax.autoscale()
    ax.margins(0.02)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(filename, dpi=210, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def run(with_plot=False):
    x, cells, left, right = read_sector(ROOT)
    check_jacobians(x, cells)
    nodes, ring, mapping, gap = assemble(x, cells, left, right)
    faces, owners = exterior(ring, mapping[:, left])
    check_jacobians(nodes, ring)
    np.savez_compressed(ROOT / "fw05_ring.npz", nodes=nodes, cells=ring, mapping=mapping, gap=gap)
    if with_plot:
        plot(nodes, ring, faces, owners, ROOT / "fw05.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--download", action="store_true", help="Only fetch the CGX input files")
    choices.add_argument("--plot", action="store_true", help="Render the wheel after assembly")
    args = parser.parse_args()
    if args.download:
        download()
    else:
        run(args.plot)
