"""可选的第二、第三组输入 / Linear sanity checks on two other public models."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.linalg import block_diag, eigvalsh
from scipy.sparse.linalg import eigsh

from nhp.fem import read_abaqus


def verify(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected file or different revision: {path}")


def dovetail(path):
    """双燕尾，固定两个支座底面。Tie each xyz triplet, separately from base constraints."""
    verify(path, "514e0d0388ece31c5236204f8b73e9cad4258f4e3aa11dd2e0ed5816f27b14a0")
    data = loadmat(path, simplify_cells=True)
    left, blade, right = (data[name] for name in ("SlotXn", "Blade", "SlotXp"))
    fixed = np.concatenate(
        [s["NdofsPreviousBodies"] + s["Master"]["Base"]["dofs"] - 1 for s in (left, right)]
    )
    pairs = data["CONNECTIVITY"].astype(int) - 1
    n = len(data["M_GLOB"])
    if np.intersect1d(fixed, pairs).size or np.unique(pairs).size != pairs.size:
        raise ValueError("Expected disjoint contacts with no constrained DOFs")
    master, slave = pairs[:, :3].ravel(), pairs[:, 3:].ravel()
    v = np.eye(n)
    v[slave] = v[master]
    v = np.delete(v, np.r_[fixed, slave], axis=1)
    print(f"Dovetail: {n} -> {n - len(fixed)} -> {v.shape[1]} DOFs, {len(pairs)} pairs")

    def project(a):
        return v.T @ (a @ v)

    mass0 = project(data["M_GLOB"])
    for j in [0, 2, 15]:
        mass = project(block_diag(left["M"], blade["M"][:, :, j], right["M"]))
        k = project(data["K_GLOB_SE"][:, :, j])
        hz = [
            np.sqrt(eigvalsh(k, m, subset_by_index=[0, 0])[0]) / (2 * np.pi) for m in (mass0, mass)
        ]
        print(f"{data['F_ax'][j]:5d} N   M_GLOB {hz[0]:.5f} Hz   paired mass {hz[1]:.5f} Hz")


def casing(path):
    """NLstep Example 03. Fixed root, open tip, no centrifugal stiffening."""
    verify(path, "9f1ac7162f11df63b794c12fa0e4e9f9b21e332a0f7a20c5f9a2150d74b2ceb5")
    with ZipFile(path) as archive, TemporaryDirectory() as tmp:
        dofs = [tuple(map(int, s.split(b"."))) for s in archive.read("blade.dof").splitlines()]
        mass, stiffness = Path(tmp) / "blade.mas", Path(tmp) / "blade.sti"
        for file in (mass, stiffness):
            with archive.open(file.name) as src, file.open("xb") as dst:
                copyfileobj(src, dst)
        fe = read_abaqus(mass, stiffness, format="coordinate", storage="upper", dofs=dofs)
    contact = (188, 190, 192, 194, 196, 198, 200, 203, 253, 255, 257, 259, 261, 263, 265, 267)
    boundary = {fe.index(node, axis) for node in contact for axis in (1, 2, 3)}
    print(f"NLstep: {len(dofs)} DOFs, {len(boundary)} contact DOFs")
    lam, v = eigsh(fe.K, M=fe.M, k=6, sigma=0, which="LM", v0=np.ones(len(dofs)))
    kv = fe.K @ v
    err = np.linalg.norm(kv - (fe.M @ v) * lam, axis=0) / np.linalg.norm(kv, axis=0)
    hz = fe.project(v).to_model().natural_frequencies()
    np.testing.assert_allclose(hz, np.sqrt(lam) / (2 * np.pi), rtol=1e-6)
    print(f"Frequencies [Hz] {hz}, max relative residual {max(err):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["dovetail", "casing"])
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    (dovetail if args.case == "dovetail" else casing)(args.file)
