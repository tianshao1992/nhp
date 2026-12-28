"""Rotor 67 压力映射 / Geometry, held-out complex pressure and stationary transfer."""

import argparse
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from nhp.fem.mistuning import sweep
from research.full_annulus import td45
from research.mistuning import rotor67
from research.mistuning.compare import peak
from research.mistuning.reduction import reduce

# 邻点数和两侧共享阈值 [m] / None uses a single cloud, without side information.
METHODS = {"nearest": (1, None), "IDW4": (4, None), "skin": (4, 1e-8), "shared": (4, 5e-5)}


def check_sectors(path, xyz, panels):
    """Verify NBF1 through NBF22 against positive rotations of all sector surface nodes."""
    with ZipFile(path) as archive:
        full = td45.read_member(archive, "full_360_FE_model.dat").decode("latin1").replace("\r", "")
    ids, ring, *_ = td45.read_mesh(full, td45.SECTORS)
    original = xyz[np.unique(panels)]
    worst = 0.0
    for j in range(td45.SECTORS):
        labels = td45.component(full, f"NBF{j + 1}") + 1
        rows = np.searchsorted(ids, labels)
        np.testing.assert_array_equal(ids[rows], labels)
        d, k = cKDTree(ring[rows]).query(td45.rotate(original, j * td45.PITCH))
        if len(rows) != len(k) or np.unique(k).size != len(rows) or d.max() > 1e-9:
            raise ValueError("Inconsistent sector numbering")
        worst = max(worst, d.max())
    return worst


def sides(x, cells, panels, *, angle=60.0):
    """Split connected Q8 skins at sharp normal changes. Reject inward panels."""
    local = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    owners = {tuple(sorted(row)): i for i, cell in enumerate(cells) for row in cell[local]}
    owner = np.array([owners[tuple(sorted(row))] for row in panels[:, :4]])
    center, du, dv = td45.surface(x[panels], np.zeros((len(panels), 2)))
    normals = td45.normal(du, dv)
    outward = center - x[cells[owner, :8]].mean(1)
    if not np.all((outward * normals).sum(1) > 0):
        raise ValueError("Inward pressure face")
    # Shared midside nodes identify an edge, avoiding accidental joining at corners.
    ids = np.repeat(np.arange(len(panels)), 4)
    edges = sparse.csr_matrix(
        (np.ones(len(ids)), (ids, panels[:, 4:].ravel())), shape=(len(panels), len(x))
    )
    i, j = (edges @ edges.T).nonzero()
    keep = (normals[i] * normals[j]).sum(1) > np.cos(np.deg2rad(angle))
    graph = sparse.csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(len(panels),) * 2)
    count, labels = connected_components(graph, directed=False)
    if count != 2:
        raise ValueError(f"Expected two skins, found {count}")
    return labels


def distance(points, patches, *, candidates=4):
    """Distance to clamped Q8 projections from neighboring face centers."""
    centers, *_ = td45.surface(patches, np.zeros((len(patches), 2)))
    k = min(candidates, len(patches))
    _, idx = cKDTree(centers).query(points, k=k)
    nodes = patches[idx.ravel()]
    query = np.repeat(points, k, axis=0)
    uv = np.zeros((len(query), 2))
    for _ in range(5):
        p, du, dv = td45.surface(nodes, uv)
        j = np.stack((du, dv), axis=1)
        metric = j @ j.transpose(0, 2, 1)
        free = uv + np.linalg.solve(metric, j @ (query - p)[:, :, None])[:, :, 0]
        uv = np.clip(free, -1, 1)
        # 到达边缘时沿另一切向修正。A clipped step alone ignores skewed coordinates.
        for i in (0, 1):
            other = 1 - i
            shift = metric[:, i, other] / metric[:, i, i] * (free[:, other] - uv[:, other])
            uv[:, i] = np.clip(free[:, i] + shift, -1, 1)
    p, *_ = td45.surface(nodes, uv)
    return np.linalg.norm(query - p, axis=1).reshape(-1, k).min(1)


def labels_from_distance(d, tol):
    """Mark ties as shared (-1). Labels are geometric hypotheses, not CFX metadata."""
    out = d.argmin(axis=1)
    out[abs(d[:, 0] - d[:, 1]) <= tol] = -1
    return out


def cross_validation(samples, d):
    """五折留出复压力 / Unweighted point errors, including ambiguous edge points."""
    pieces = np.array_split(np.random.default_rng(67).permutation(len(samples)), 5)
    p = samples[:, 3] + 1j * samples[:, 4]
    mask = np.abs(d[:, 0] - d[:, 1])
    result = {}
    for method, (k, tol) in METHODS.items():
        fit = np.zeros_like(p)
        side = np.full(len(p), -1) if tol is None else labels_from_distance(d, tol)
        for fold in pieces:
            train = np.ones(len(p), bool)
            train[fold] = False
            for region in np.unique(side[fold]):
                chosen = train & ((region == -1) | (side == -1) | (side == region))
                test = fold[side[fold] == region]
                r, idx = cKDTree(samples[chosen, :3]).query(
                    samples[test, :3], k=list(range(1, k + 1))
                )
                w = np.maximum(r, 1e-15) ** -2
                fit[test] = (w * p[chosen][idx]).sum(1) / w.sum(1)
        result[method] = []
        for m in (mask >= 0, mask < 1e-3, mask <= 5e-5):
            norm = np.linalg.norm(p[m])
            result[method].append(np.linalg.norm((fit - p)[m]) / norm if norm else np.nan)
    return result


def crossing_area(x, panels, samples, labels, d, order=9):
    """Fraction of pressure area with any opposite-side point among four neighbors."""
    q, w = np.polynomial.legendre.leggauss(order)
    uv = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
    n, du, dv = td45.shape(uv)
    area = (
        np.linalg.norm(np.cross(du @ x[panels], dv @ x[panels]), axis=-1) * np.outer(w, w).ravel()
    )
    _, idx = cKDTree(samples[:, :3]).query(n @ x[panels], k=4)
    tag = labels_from_distance(d, METHODS["shared"][1])[idx]
    cross = (tag != -1) & (tag != labels[:, None, None])
    return area[cross.any(-1)].sum() / area.sum()


def partition(x, cells, panels, samples):
    """以 Q8 法向与投影辨别两侧。Return panel labels and two distances per sample."""
    labels = sides(x, cells, panels)
    d = np.column_stack([distance(samples[:, :3], x[panels[labels == j]]) for j in (0, 1)])
    return labels, d


def mapped_force(x, cells, panels, samples, *, method="shared", order=9):
    """Consistent complex load in N, flattened xyz. See rotor67.inputs for SI arrays."""
    labels, d = partition(x, cells, panels, samples)
    return mapping(x, panels, samples, labels, d, method, order)


def mapping(x, panels, samples, labels, d, method, order):
    k, tol = METHODS[method]
    if tol is None:
        return rotor67.pressure(x, panels, samples, neighbors=k, order=order)[0]
    side = labels_from_distance(d, tol)
    return sum(
        rotor67.pressure(
            x, panels[labels == j], samples[(side == j) | (side == -1)], neighbors=k, order=order
        )[0]
        for j in (0, 1)
    )


def resultants(x, force):
    """积分后的复合力 N 与对原点力矩 N·m / Global xyz components."""
    f = force.reshape(-1, 3)
    return f.sum(0), np.cross(x, f).sum(0)


def transfer(model, delta, loads, solver):
    """One common basis. Change only the projected force, keeping the point of observation."""
    basis, vectors = reduce(model, len(delta), solver=solver)
    hz = np.linspace(338.0, 410.0, 3601)
    print("basis, frequency range [Hz], loss", basis.lam.size, hz[[0, -1]], 0.01)
    print("EO method |first Ritz drive|, Hz, blade, tip [μm], peak/mean")
    for eo in (2, -2):
        shape = model.trace(eo % len(delta), len(delta)) @ vectors[eo]
        for name, f in loads.items():
            drive = basis.drive.copy()
            drive[eo] = shape.conj().T @ f
            if name == "IDW4-3":
                np.testing.assert_allclose(drive[eo], basis.drive[eo], rtol=1e-10, atol=1e-10)
            system = replace(basis, drive=drive).system(delta, eo)
            y = sweep(*system, hz, 0.01)
            freq, blade, amp, ratio = peak(hz, y)
            print(eo, name, abs(drive[eo, 0]), freq, blade, amp * 1e6, ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=td45.DEFAULT)
    parser.add_argument(
        "--solver", choices=("scipy", "pardiso"), help="Include a 330-coordinate response study"
    )
    args = parser.parse_args()
    x, cells, _, _, panels, samples, _, _ = rotor67.inputs(args.file)
    print("NBF sector check [m]", check_sectors(args.file, x, panels))
    labels, d = partition(x, cells, panels, samples)
    print("faces per skin", np.bincount(labels))
    print("ambiguous / skin A / skin B", np.bincount(labels_from_distance(d, 1e-8) + 1))
    gap = abs(d[:, 0] - d[:, 1])
    print("holdout counts", len(samples), (gap < 1e-3).sum(), (gap <= 5e-5).sum())
    print("crossing fraction of pressure area", crossing_area(x, panels, samples, labels, d))
    for name, value in cross_validation(samples, d).items():
        print(name, "relative complex errors on all / <1 mm / ≤50 μm", np.round(value, 6))
    loads = {}
    for method in METHODS:
        for order in (3, 5, 9, 13):
            name = f"{method}-{order}"
            f = mapping(x, panels, samples, labels, d, method, order)
            loads[name] = f
            force, moment = resultants(x, f)
            print(name, "resultant", force.round(6), "moment", moment.round(6))
    if args.solver:
        model, delta = rotor67.sector(args.file)
        np.testing.assert_allclose(model.force, loads["IDW4-3"])
        loads["IDW4-3-conj"] = model.force.conj()
        transfer(model, delta, loads, args.solver)


if __name__ == "__main__":
    main()
