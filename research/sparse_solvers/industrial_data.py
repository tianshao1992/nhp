"""公开工业矩阵 / Verify published inputs before loading. No implicit downloads."""

import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.io import loadmat, mmread

# External inputs outlive individual runs. 可只读挂载同一份已校验数据。
FOLDER = Path(
    os.getenv("NHP_INDUSTRIAL_DATA")
    or Path(__file__).parents[1] / "benchmarks" / "industrial" / "inputs"
)
SUITE = {
    "ct20stif": "Boeing",
    "pwtk": "Boeing",
    "crankseg_1": "GHS_psdef",
    "bmw7st_1": "GHS_psdef",
    "audikw_1": "GHS_psdef",
    "nasa4704": "Nasa",
    "BenElechi1": "BenElechi",
    "gyro": "Oberwolfach",
}
RAIL = (79841, 317377, 1265537)
DIGEST = {
    "audikw_1": "617118ff6c86dea6e395fb1fda8b9462924651e321453fffbefe88eab51a864e",
    "BenElechi1": "6662cf885f0e28a690eef1b8aab1f64f203f4ff58c13b05f603f2181d11ed506",
    "bmw7st_1": "10b0a71204cdf572abe37b201744bda1af0bb0000caeed3df3fc5a34310b395e",
    "crankseg_1": "26e6ee5e817feeb4868216a678d73e186ac1d0d4362f7c400faadc8a71530485",
    "ct20stif": "ad700b4d5c449423840215d09830d9eb1bd15cc5a932db77ffd7830728a5d0cf",
    "fenics_rail_1265537": "586b5d2ec07706754403ff121a06c53f0a4111ca0c63adf6224e79bb7329c972",
    "fenics_rail_317377": "289f07c66dd34c70beaeebacec0fa0a243e3d1b884d850adf150c5dd4a6fbb92",
    "fenics_rail_79841": "daf7abcbe27b5b9c04c0379f8910cb0e47d5a4cbc5f31f64239c78f8b496aeb6",
    "gyro": "6aa540bdc66e66ead5329e524094f62ea9bbf49a9b0864081f25f34b9e51c1cc",
    "nasa4704": "5f2d7c3d90dcf59d8ee64c6896dbd30f41ce2afd7f636e31137654c5a4e77dce",
    "pwtk": "a93ada4bacc724cf9e88731bf863bfdddff56c384eddca76ac4390ceb051d553",
}


def verify_file(path, sha256):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def source(key, *, download=False):
    """Validate a cached file, or explicitly fetch it. 不覆盖校验失败的缓存。"""
    if key not in DIGEST:
        raise ValueError(f"Unknown dataset: {key}")
    if key in SUITE:
        name = f"{key}.mat"
        # Use the collection's HTTPS mirror directly, avoiding HTTP redirects.
        url = f"https://www.cise.ufl.edu/research/sparse/mat/{SUITE[key]}/{name}"
    else:
        name = f"{key}.zip"
        url = f"https://zenodo.org/api/records/5113560/files/{name}/content"
    return verified_input(name, url, DIGEST[key], download=download)


def verified_input(name, url, sha256, *, download=False):
    path = FOLDER / name
    if download and not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=FOLDER, delete=False) as file:
            tmp = Path(file.name)
        try:
            with urlopen(url, timeout=180) as response, tmp.open("wb") as file:
                copyfileobj(response, file)
            verify_file(tmp, sha256)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        verify_file(path, sha256)
    return path


def suite(key):
    """Load the complete SuiteSparse Problem, including sparse right-hand sides."""
    problem = loadmat(source(key), simplify_cells=True)["Problem"]
    if problem["name"] != f"{SUITE[key]}/{key}":
        raise ValueError("Unexpected SuiteSparse matrix")
    return problem


def rail(n, *, lumped_mass=False):
    """FEniCS Rail, Saak & Behr. Steady K X = B, six outputs from getrail.m."""
    with ZipFile(source(f"fenics_rail_{n}")) as archive:

        def read(key):
            with archive.open(f"ODE_{n}_{key}.mtx") as file:
                return mmread(file)

        a = read("S") + read("M_GAMMA")
        b = read("B")
        if lumped_mass:
            mass = read("M").tocsr() @ np.ones(n)
    # MATLAB indices are one-based. 前两行按作者定义保留，未重新归一化。
    c = sparse.lil_matrix((6, n))
    for i, (nodes, weights) in enumerate(
        (
            ([4, 22, 60], [-1, -1, 3]),
            ([2, 3, 63], [-1, -1, 2]),
            ([43, 51], [-1, 1]),
            ([47, 55], [-1, 1]),
            ([9, 16, 92], [-1, -1, 2]),
            ([10, 15, 34, 83], [-1, -1, -1, 3]),
        )
    ):
        c[i, np.array(nodes) - 1] = weights
    if lumped_mass:
        return a, b, c.tocsr(), mass
    return a, b, c.tocsr()
