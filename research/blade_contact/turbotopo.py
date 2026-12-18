"""TurboTopo 专用输入核验 / Read the published pyHarm regression case, without running it."""

import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
from scipy.linalg import block_diag

from nhp.fem import FEMatrices

RESULTS = Path(__file__).with_name("results")
DATA = RESULTS / "turbotopo"
REV = "ce9588a84e3e702317c30d8663ae527c26c522f0"
URL = f"https://gitlab.com/drti/pyharm/-/raw/{REV}/tests/nonregression/NonRegressionData/turbotopo"
DIGEST = {
    "aube_ABQ.h5": "30a4f8c6a38061a4434e4eec5778c8c140644db1ef2292dae22334c9fc20e2e3",
    "disque_ABQ.h5": "04f75cdc15a27805dff6af456984f8bd303db458df79582e552b92d501708a33",
    "input_file.json": "a83b999d9ae5f121410fab0acc2d06276b7a7af695dc83b46c16be284915aeac",
    "ref_sol.csv": "594c238fd91ff9b0ce085485bcd9e39c01f45d99fb33b3265cf0fc6785f4de6e",
}


def inputs(download=False):
    """仅显式请求时下载缺失文件 / Never overwrite existing inputs."""
    for name, digest in DIGEST.items():
        path = DATA / name
        if path.exists():
            raw = path.read_bytes()
        elif download:
            with urlopen(f"{URL}/{name}", timeout=45) as response:
                raw = response.read(1_000_000)
        else:
            raise FileNotFoundError(f"{path} missing. Run with --download first.")
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected data for {name} at revision {REV}")
        if not path.exists():
            DATA.mkdir(exist_ok=True, parents=True)
            path.write_bytes(raw)
    return json.loads((DATA / "input_file.json").read_bytes())


def component(name):
    """LOCF 从 1 计数。LOCA 独立记录节点号和方向。末尾模态行没有物理点。"""
    with h5py.File(DATA / name, "r") as file:
        se, mesh = file["Data_SE/Onde_0"], file["Data_EF/maillage"]
        rows = se["LOCF"][:].reshape(-1, 3) - 1
        idx = rows[:, 0] // 3
        ids = mesh["NOE_NUM"][:][idx]
        np.testing.assert_array_equal(rows, 3 * idx[:, None] + np.arange(3))
        np.testing.assert_array_equal(
            se["LOCA"][: rows.size].reshape(-1, 3), 100 * ids[:, None] + [10, 20, 30]
        )
        mass, stiffness = se["MASSE"][:], se["RAIDEUR"][:]
        np.testing.assert_array_equal(mass, mass.T)
        np.testing.assert_array_equal(stiffness, stiffness.T)
        np.linalg.cholesky(mass)
        return mass, stiffness, ids, mesh["NOE_COORD"][:][idx]


def assemble(case, *, change_frame=False):
    """组装未连接结构和界面 B。原文件中的方向只作检查，不自动更换。"""
    ma, ka, a, xa = component("aube_ABQ.h5")
    md, kd, d, xd = component("disque_ABQ.h5")

    def damping(name, m, k):
        rayleigh = case["substructures"][name]["damping"]["Rayleigh"]
        return rayleigh["coef_M"] * m + rayleigh["coef_K"] * k

    fe = FEMatrices(
        M=block_diag(ma, md),
        C=block_diag(damping("Aube", ma, ka), damping("Disque", md, kd)),
        K=block_diag(ka, kd),
    )
    links = case["connectors"]
    pairs = [v for v in links.values() if v["type"] == "DLFT3D"]
    ia, idisk = (np.array([v["connect"][s][0] for v in pairs]) for s in ("Aube", "Disque"))
    if len(np.unique(ia)) != len(pairs) or len(np.unique(idisk)) != len(pairs):
        raise ValueError("This elimination assumes disjoint pairs")
    xyz = xa[ia]
    np.testing.assert_array_equal(xyz, xd[idisk])

    # 用每个接触面的全部节点拟合平面 / Compare input normals with plane normals.
    axes = np.array([case["coordinates"][v["coordinatesystem"]] for v in pairs])
    if change_frame:  # Only for the separate sensitivity calculation.
        axes[(a[ia] == 937) & (d[idisk] == 271)] = case["coordinates"]["rightside"]
    axes /= np.linalg.norm(axes, axis=2, keepdims=True)
    for side in (xyz[:, 1] < 0, xyz[:, 1] > 0):
        plane = xyz[side]
        normal = np.linalg.svd(plane - plane.mean(axis=0), full_matrices=False)[2][-1]
        alignment = np.abs(axes[:, 0] @ normal)
        for j in np.flatnonzero(side & (alignment < 0.999)):
            print(f"Check normal: FE nodes {a[ia[j]]} / {d[idisk[j]]}, |dot|={alignment[j]:.2g}")

    eye = np.eye(fe.M.shape[0])
    i = (3 * ia[:, None] + np.arange(3)).ravel()
    j = (len(ma) + 3 * idisk[:, None] + np.arange(3)).ravel()
    b = (axes @ (eye[i] - eye[j]).reshape(-1, 3, len(eye))).reshape(len(i), -1)
    # 全粘条件 B V = 0 / Identify the three translations at each coincident pair.
    eye[j] = eye[i]
    v = np.delete(eye, j, axis=1)
    np.testing.assert_allclose(b @ v, 0, atol=1e-14)
    np.testing.assert_allclose(b @ b.T, 2 * np.eye(len(i)), atol=1e-14)
    force = links["Forcing"]
    tip = 3 * force["connect"]["Aube"][0] + force["dirs"][0]
    return fe, b, v, tip, xyz
