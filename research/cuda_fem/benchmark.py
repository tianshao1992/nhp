"""比较 Academic Rotor 扇区装配 / Time T4 assembly to host CSR, then check ND2 modes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import eigsh, norm

from nhp.fem import assemble_t4
from research.full_annulus.academic import DEFAULT, PITCH, make_blocks, read_sector
from research.full_annulus.assembly import cyclic, tetrahedra

MATERIAL = dict(young=210e9, poisson=0.3, density=7800.0)


def _warp(x, cells, **material):
    import warp as wp

    with wp.ScopedLogLevel(wp.LOG_WARNING):
        sector = assemble_t4(x, cells, backend="warp", **material)
        wp.synchronize_device("cuda:0")
    return sector


def measure(mesh, assemble, repeat):
    """首次调用单列 / Include lazy imports, transfers and synchronization, exclude modal checks."""
    times = []
    for _ in range(repeat + 1):
        start = perf_counter()
        sector = assemble(mesh.x, mesh.cells, **MATERIAL)
        times.append(1000 * (perf_counter() - start))
    return sector, times[0], np.median(times[1:])


def modes(mesh, sector):
    """节径 2 的前四阶 / Relative residual of K u = λ M u for each cyclic mode."""
    _, mass, stiffness = make_blocks(mesh, sector)
    m, k = cyclic(*mass, 2 * PITCH), cyclic(*stiffness, 2 * PITCH)
    lam, u = eigsh(k, M=m, k=4, sigma=0.0, v0=np.ones(k.shape[0]))
    ku = k @ u
    residual = np.linalg.norm(ku - (m @ u) * lam, axis=0) / np.linalg.norm(ku, axis=0)
    if not (np.all(lam > 0) and residual.max() < 1e-6):
        raise ArithmeticError(f"Invalid ND2 eigenpairs: {lam=}, {residual=}")
    return np.sqrt(np.sort(lam)) / (2 * np.pi), residual.max()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT, help="Pinned ZIP or Blade.xlsx")
    parser.add_argument("--repeat", type=int, default=9, help="Timed calls after the first")
    parser.add_argument("--warp", action="store_true", help="Include Warp FEM on CUDA device 0")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if not args.file.is_file():
        parser.error("Use --file or run python -m research.full_annulus.academic --download")

    mesh = read_sector(args.file)
    print(f"{len(mesh.x)} nodes, {len(mesh.cells)} T4, warm median of {args.repeat} calls")
    methods = {"scikit-fem": assemble_t4, "NumPy": tetrahedra}
    if args.warp:
        methods["Warp"] = _warp
    results = {}
    for name, assemble in methods.items():
        sector, first, warm = measure(mesh, assemble, args.repeat)
        hz, residual = modes(mesh, sector)
        print(f"{name}: first {first:.3f} ms, warm {warm:.3f} ms")
        print(f"  ND2 Hz {hz}, max relative residual {residual:.3g}")
        for other, (ref, ref_hz) in results.items():
            dm = norm(sector.M - ref.M) / norm(ref.M)
            dk = norm(sector.K - ref.K) / norm(ref.K)
            df = np.max(abs(hz / ref_hz - 1))
            print(f"  vs {other}: relative M {dm:.3g}, K {dk:.3g}, max frequency {df:.3g}")
            if not (dm < 1e-10 and dk < 1e-10 and df < 1e-7):
                raise ArithmeticError(f"{name} and {other} disagree")
        results[name] = sector, hz


if __name__ == "__main__":
    main()
