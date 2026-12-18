"""同网格三后端 / Assembly to host CSR, followed by the same CPU modal and forced solves."""

import argparse
import os
from functools import partial
from importlib.metadata import version
from math import tau
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import eigsh, norm, spsolve

from nhp.fem import assemble_t4
from nhp.fem.cyclic import cyclic
from nhp.models import ndcsi4
from nhp.tools.Results import write_csv
from research.full_annulus.academic import DEFAULT, PITCH, make_blocks, read_sector
from research.full_annulus.assembly import tetrahedra
from research.shroud import mesh as shroud

MATERIAL = dict(young=210e9, poisson=0.3, density=7800.0)


def rotor_system(mesh, fe):
    """18 叶盘 ND2 / Same two components at node 459 as in the reduction benchmark."""
    free, mass, stiffness = make_blocks(mesh, fe)
    m, k = (cyclic(*blocks, 2 * PITCH) for blocks in (mass, stiffness))
    load = np.zeros(m.shape[0])
    port = 3 * np.flatnonzero(free == mesh.load).item()
    load[[port, port + 2]] = [1, 0.1]
    return m, k, 4 * m, load, 140.0


def shroud_system(x, cells, groups, fe):
    """八叶盘 EO4 / Open faces with the same area-weighted drive as the friction study."""
    disk, crown = ndcsi4.connections(x, groups)
    t0, t1 = ndcsi4.trace(len(x), groups["DIRICHLET"], [disk])
    t = t0 - t1  # EO4: exp(−i 4π/4) = −1.
    m, k = (t.T @ a @ t for a in (fe.M, fe.K))
    load = np.zeros_like(x)
    _, area = ndcsi4.patch(x, cells, crown[1])
    for side in crown:
        load[side] = (area / area.sum())[:, None] * [0.2, 0, 0.5]
    w1, w2 = tau * np.array([2696.62371606, 2989.71580790])
    beta = 2 * 0.003 / (w1 + w2)
    return m, k, beta * (w1 * w2 * m + k), t.T @ load.ravel(), 2800.0


def solve(m, k, c, load, hz):
    """独立校核 / Modal residual and physical complex forced displacement vector."""
    lam, v = eigsh(k, M=m, k=4, sigma=0.0, v0=np.ones(k.shape[0]))
    kv = k @ v
    modal = np.linalg.norm(kv - (m @ v) * lam, axis=0) / np.linalg.norm(kv, axis=0)
    w = tau * hz
    z = k + 1j * w * c - w**2 * m
    u = spsolve(z.tocsc(), load)
    defect = np.linalg.norm(z @ u - load) / np.linalg.norm(load)
    if not (np.all(lam > 0) and modal.max() < 1e-6 and defect < 1e-7):
        raise ArithmeticError(f"Unreliable linear response: {modal=}, {defect=}")
    return np.sqrt(np.sort(lam)) / tau, u, modal.max(), defect


def compare(methods, system, repeat):
    """轮换次序，首轮单列 / Separate setup from subsequent interleaved measurements."""
    if repeat < 1:
        raise ValueError("repeat must be positive")
    names = list(methods)
    rows, summary = [], []
    for i in range(repeat + 1):
        start = i % len(names)
        for name in names[start:] + names[:start]:
            t0 = perf_counter()
            fe = methods[name]()
            if name == "Warp CUDA":
                import warp as wp

                wp.synchronize_device("cuda:0")
            t1 = perf_counter()
            matrices = system(fe)
            t2 = perf_counter()
            freq, u, modal, forced = solve(*matrices)
            t3 = perf_counter()
            if i == 0 and name == names[0]:
                ref, f0, u0 = fe, freq, u
            dm = norm(fe.M - ref.M) / norm(ref.M)
            dk = norm(fe.K - ref.K) / norm(ref.K)
            df = np.max(np.abs(freq / f0 - 1))
            du = np.linalg.norm(u - u0) / np.linalg.norm(u0)
            if not (dm < 1e-10 and dk < 1e-10 and df < 1e-7 and du < 1e-7):
                raise ArithmeticError(f"{name} mismatch: {dm=}, {dk=}, {df=}, {du=}")
            rows.append(
                dict(
                    backend=name,
                    run=i,
                    assembly_ms=1000 * (t1 - t0),
                    cyclic_ms=1000 * (t2 - t1),
                    solve_ms=1000 * (t3 - t2),
                    total_ms=1000 * (t3 - t0),
                    mass_error=dm,
                    stiffness_error=dk,
                    frequency_error=df,
                    response_error=du,
                    modal_residual=modal,
                    forced_residual=forced,
                    first_Hz=freq[0],
                    drive_Hz=matrices[-1],
                )
            )
    for name in names:
        first, *warm = [r for r in rows if r["backend"] == name]
        q1, mid, q3 = np.percentile([r["assembly_ms"] for r in warm], [25, 50, 75])
        total = np.median([r["total_ms"] for r in warm])
        if name == names[0]:
            base, base_total = mid, total
        summary.append(
            dict(
                backend=name,
                repeat=repeat,
                first_ms=first["assembly_ms"],
                q1_ms=q1,
                median_ms=mid,
                q3_ms=q3,
                speedup=base / mid,
                total_ms=total,
                total_speedup=base_total / total,
            )
        )
        print(
            f"{name:12}  first {first['assembly_ms']:8.2f}  warm {mid:7.2f} ms "
            f"({base / mid:.2f}x)  total {total:7.2f} ms ({base_total / total:.2f}x)",
            flush=True,
        )
    return rows, summary


def run(case, path, repeat, warp):
    if case == "rotor":
        mesh = read_sector(path)
        assemble = partial(assemble_t4, mesh.x, mesh.cells, **MATERIAL)
        system = partial(rotor_system, mesh)
        out = Path(__file__).parent / "results"
    else:
        data = shroud.simple()
        assemble = partial(ndcsi4.assemble, *data[:2])
        system = partial(shroud_system, *data)
        out = shroud.OUT
    methods = {"scikit-fem": assemble}
    if case == "rotor":
        methods["NumPy"] = partial(tetrahedra, mesh.x, mesh.cells, **MATERIAL)
    if warp:
        import warp as wp

        print("Warp", wp.__version__)
        methods["Warp CPU"] = partial(assemble, backend="warp", device="cpu")
        if wp.is_cuda_available():
            print("GPU", wp.get_device("cuda:0").name)
            methods["Warp CUDA"] = partial(assemble, backend="warp", device="cuda:0")
        else:
            print("No CUDA device, comparing CPU implementations only.")
    print(
        case, "scikit-fem", version("scikit-fem"), "OMP_NUM_THREADS", os.getenv("OMP_NUM_THREADS")
    )
    rows, summary = compare(methods, system, repeat)
    write_csv(out / "assembly_runs.csv", rows)
    write_csv(out / "assembly_summary.csv", summary)
    print(
        "Worst M, K, frequency and forced differences",
        [
            float(max(r[k] for r in rows))
            for k in ("mass_error", "stiffness_error", "frequency_error", "response_error")
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("rotor", "shroud", "both"), default="rotor")
    parser.add_argument("--file", type=Path, default=DEFAULT, help="Pinned ZIP or Blade.xlsx")
    parser.add_argument("--repeat", type=int, default=9, help="Timed calls after the first")
    parser.add_argument("--warp", action="store_true", help="Include Warp CPU and available CUDA")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.case != "shroud" and not args.file.is_file():
        parser.error("Use --file or run python -m research.full_annulus.academic --download")
    for case in ("rotor", "shroud") if args.case == "both" else [args.case]:
        if case == "shroud" and not (shroud.OUT / Path(ndcsi4.H8[0]).name).is_file():
            parser.error("Run python -m examples.shroud.geometry --download first")
        run(case, args.file, args.repeat, args.warp)


if __name__ == "__main__":
    main()
