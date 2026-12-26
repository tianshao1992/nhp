"""18 叶整盘的可选 GPU 试验 / Synthetic neighbor links, no physical shroud data."""

import argparse
from math import pi, tau
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import norm, spsolve

from nhp import HarmonicBalance, HBConfig, NewtonSolver
from nhp.fem import FEMatrices, assemble_t4, craig_bampton
from nhp.fem.cyclic import cyclic, ring
from nhp.models.blade import BladeFriction, blade_load
from research.full_annulus.academic import DEFAULT, PITCH, SECTORS, make_blocks, read_sector

MATERIAL = dict(young=210e9, poisson=0.3, density=7800.0)
OMEGA = tau * 140
ORDER = 2


def structure(mesh, sector):
    """保留每扇区节点 459 的局部 x,z。Full linear reference via nodal diameter 2."""
    free, m, k = make_blocks(mesh, sector)
    mass = ring(*m, SECTORS)
    fe = FEMatrices(M=mass, K=ring(*k, SECTORS), C=4 * mass)
    ports = 3 * np.flatnonzero(free == mesh.load).item() + np.array([0, 2])
    boundary = (3 * len(free) * np.arange(SECTORS)[:, None] + ports).ravel()
    phase = ORDER * PITCH
    z = cyclic(*k, phase) + (4j * OMEGA - OMEGA**2) * cyclic(*m, phase)
    force = np.zeros(z.shape[0])
    force[ports] = [1, 0.1]
    reference = spsolve(z, force)[ports]
    return fe, boundary, reference


def ring_problem(reduced, *, samples=128, mu=0.3):
    """仅验证接口 / Artificial links in sector-local coordinates, sampled Jenkins law."""
    model = reduced.to_model()
    dofs = tuple(range(2 * SECTORS))
    load = blade_load(dofs, blades=SECTORS, nodal_diameter=ORDER, amplitude=1)
    force = BladeFriction(dofs, kx=1e6, ky=2e6, n0=1, mu=mu, af=pi / 4, Nb=SECTORS)
    config = HBConfig(harmonics=1, samples=samples, derivatives="analytic")
    return HarmonicBalance(model, load, force, config)


def response(reduced, reference):
    hb = ring_problem(reduced)

    # 无接头时，降阶行波响应对比独立扇区解。Fourier sign is cosine - i sine.
    f = hb.forcing(hb.scalar(OMEGA)).numpy().reshape(4, -1)
    z = (reduced.K - OMEGA**2 * reduced.M + 1j * OMEGA * reduced.C).toarray()
    linear = np.linalg.solve(z, f[2] - 1j * f[3])[:2]
    err = np.linalg.norm(linear - reference) / np.linalg.norm(reference)
    start = perf_counter()
    solver = NewtonSolver(hb)
    q = solver.solve_w_X(OMEGA).numpy().reshape(4, -1)[:, : 2 * SECTORS]
    print(f"Linear port error {err:.3g}, nonlinear x1 {np.hypot(*q[2:, 0]):.9g} m")
    print(
        f"Newton {perf_counter() - start:.3f} s, {solver.last_info.iterations} corrections, "
        f"scaled residual {solver.last_info.scaled_residual:.3g}"
    )
    return q, err


def run(mesh, sector, cuda):
    fe, boundary, reference = structure(mesh, sector)
    v, hz, stats = craig_bampton(fe, boundary, modes=18, cuda=cuda, enrich=True)
    print("cuDSS" if cuda else "SuperLU", f"{v.shape[0]} -> {v.shape[1]}")
    print("  ".join(f"{key}={value:.5g}" for key, value in stats.items()))
    responses = []
    for columns in (len(boundary) + len(hz), v.shape[1]):
        start = perf_counter()
        reduced = fe.project(v[:, :columns])
        print(f"r={columns}, CPU projection {perf_counter() - start:.3f} s")
        q, error = response(reduced, reference)
        if columns == v.shape[1] and not error < 1e-5:
            raise ArithmeticError("Enriched linear response disagrees with the full sector")
        responses.append(q)
    return hz, np.stack(responses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Also run Warp FEM and cuDSS")
    parser.add_argument("--file", type=Path, default=DEFAULT, help="Verified ZIP or Blade.xlsx")
    args = parser.parse_args()
    if not args.file.is_file():
        parser.error("Use --file or run python -m research.full_annulus.academic --download")
    mesh = read_sector(args.file)
    start = perf_counter()
    sector = assemble_t4(mesh.x, mesh.cells, **MATERIAL)
    print(f"scikit-fem T4 {perf_counter() - start:.4f} s")
    cpu_hz, cpu_q = run(mesh, sector, False)
    if args.compare:
        for label in ("first", "repeat"):
            start = perf_counter()
            gpu = assemble_t4(mesh.x, mesh.cells, backend="warp", **MATERIAL)
            print(f"Warp T4 {label} {perf_counter() - start:.4f} s")
        for name in ("M", "K"):
            a, b = getattr(sector, name), getattr(gpu, name)
            error = norm(b - a) / norm(a)
            print(f"Warp {name} relative error {error:.3g}")
            if not error < 1e-10:
                raise ArithmeticError(f"Mismatch in sector {name}")
        gpu_hz, gpu_q = run(mesh, gpu, True)
        # 重根的模态可旋转。Compare frequencies and physical ports, not raw eigenvectors.
        np.testing.assert_allclose(cpu_hz, gpu_hz, rtol=1e-7, atol=0.0)
        diff = np.linalg.norm(gpu_q - cpu_q, axis=(1, 2)) / np.linalg.norm(cpu_q, axis=(1, 2))
        print(f"Max relative frequency difference {np.max(abs(gpu_hz / cpu_hz - 1)):.3g}")
        print(f"Relative port differences {diff}")
        if not np.all(diff < 1e-6):
            raise ArithmeticError("Reduced HB responses disagree")


if __name__ == "__main__":
    main()
