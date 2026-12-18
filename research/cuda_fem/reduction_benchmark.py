"""Craig–Bampton 降阶对照 / SuperLU or blocking cuDSS solves, CPU ARPACK and projection.

Trial 0 is the first call for each model and backend. Only later trials enter
the medians. Exclude mesh assembly, the direct reference and response checks.
"""

import argparse
from dataclasses import dataclass
from math import tau
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import spsolve

from nhp.fem import FEMatrices, assemble_t4, craig_bampton
from nhp.models import ndcsi4
from nhp.tools.Results import write_csv
from research.cuda_fem.run import MATERIAL, OMEGA, ORDER, structure
from research.full_annulus.academic import PITCH, SECTORS, read_sector
from research.sector_mesh.mesh import OUT, simple


@dataclass
class Case:
    name: str
    fe: FEMatrices
    boundary: np.ndarray
    modes: int
    omega: float
    load: np.ndarray
    reference: np.ndarray


def shroud():
    """开口叶冠，节径 4 / Real anti-periodic disk trace. Retain both 16-node xyz faces."""
    x, cells, groups = simple()
    disk, crown = ndcsi4.connections(x, groups)
    t0, t1 = ndcsi4.trace(len(x), groups["DIRICHLET"], [disk])
    t = t0 - t1
    fe = ndcsi4.assemble(x, cells).project(t)
    rows = (3 * np.concatenate(crown)[:, None] + np.arange(3)).ravel()
    ports = t[rows]
    if not (np.all(np.diff(ports.indptr) == 1) and np.all(ports.data == 1)):
        raise ArithmeticError("The shroud faces must remain independent physical coordinates")
    b = ports.indices
    omega = tau * 2800
    # 每个端口依次施加单位力 / Full 96 × 96 undamped receptance, before reduction.
    reference = spsolve(fe.K - omega**2 * fe.M, ports.T.toarray())[b]
    return Case("shroud", fe, b, 24, omega, np.eye(len(b)), reference)


def rotor():
    """18 叶整盘 / Compare the first port pair with the independent ND2 sector solution."""
    mesh = read_sector()
    sector = assemble_t4(mesh.x, mesh.cells, **MATERIAL)
    fe, b, reference = structure(mesh, sector)
    force = np.kron(np.exp(-1j * ORDER * PITCH * np.arange(SECTORS)), [1.0, 0.1])
    return Case("rotor", fe, b, 18, OMEGA, force, reference)


def _response(case, reduced):
    w = case.omega
    z = reduced.K - w**2 * reduced.M + 1j * w * reduced.C
    f = np.zeros((z.shape[0], *case.load.shape[1:]), dtype=case.load.dtype)
    f[: len(case.boundary)] = case.load
    return np.linalg.solve(z.toarray(), f)[: len(case.reference)]


def benchmark(case, repeat=3, cuda=False):
    """两后端共用同一组 scikit-fem 矩阵 / Compare physical quantities after timing."""
    if repeat < 1:
        raise ValueError("repeat must be positive")
    rows = []
    fe, b = case.fe, case.boundary
    for gpu in [False, True] if cuda else [False]:
        backend = "cuDSS" if gpu else "SuperLU"
        for trial in range(repeat + 1):
            start = perf_counter()
            v, hz, stats = craig_bampton(fe, b, case.modes, cuda=gpu, enrich=True)
            split = perf_counter()
            reduced = fe.project(v)
            end = perf_counter()

            # 重根振型可旋转 / Compare mass-weighted subspaces instead of vector signs.
            phi = v[:, len(b) : len(b) + case.modes]
            response = _response(case, reduced)
            if not rows:
                cpu_hz, cpu_ports, cpu_mphi = hz, response, fe.M @ phi
            singular = np.linalg.svd(cpu_mphi.T @ phi, compute_uv=False)
            norm = np.linalg.norm
            row = dict(
                case=case.name,
                backend=backend,
                trial=trial,
                dofs=v.shape[0],
                boundary=len(b),
                modes=len(hz),
                reduced=v.shape[1],
                hz=case.omega / tau,
                total_s=end - start,
                basis_s=split - start,
                projection_s=end - split,
                **stats,
                port_error=norm(response - case.reference) / norm(case.reference),
                frequency_diff=np.max(abs(hz / cpu_hz - 1)),
                port_diff=norm(response - cpu_ports) / norm(cpu_ports),
                subspace_error=np.max(abs(singular - 1)),
            )
            if not (
                row["port_error"] < 1e-5
                and row["frequency_diff"] < 1e-7
                and row["port_diff"] < 1e-7
                and row["subspace_error"] < 1e-7
                and (not rows or row["reduced"] == rows[0]["reduced"])
            ):
                raise ArithmeticError(f"Inconsistent reduction: {row}")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("rotor", "shroud", "both"), default="shroud")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cuda", action="store_true", help="Also time cuDSS with CPU ARPACK")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for build, folder in [(shroud, OUT), (rotor, Path(__file__).parent / "results")]:
        if args.case not in ("both", build.__name__):
            continue
        case = build()
        rows = benchmark(case, args.repeat, args.cuda)
        write_csv(folder / f"reduction_{case.name}.csv", rows)
        for first in (r for r in rows if r["trial"] == 0):
            warm = [r for r in rows if r["backend"] == first["backend"] and r["trial"] > 0]
            keys = ("static_s", "modes_s", "basis_s", "projection_s", "total_s")
            medians = "  ".join(f"{key}={np.median([r[key] for r in warm]):.6g}" for key in keys)
            print(
                f"{case.name} {first['backend']} + CPU ARPACK, {first['dofs']} → {first['reduced']}, "
                f"first {first['total_s']:.6g} s, median of {len(warm)}: {medians}"
            )


if __name__ == "__main__":
    main()
