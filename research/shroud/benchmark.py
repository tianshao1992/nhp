"""叶冠摩擦 / Compare H8 assembly backends through the same CPU EO4 and HB solves."""

import argparse
from importlib import import_module
from math import tau
from statistics import median
from time import perf_counter

import numpy as np

from examples.shroud import model
from examples.shroud.geometry import MESH
from examples.shroud.response import amplitude, contact, solve
from nhp.tools.Results import write_csv

energy = import_module("examples.2011_flutter_energy.shroud").energy
HZ = 2800
PRELOADS = (0.05, 0.5, 1.3)
ORDERS = (5, 7)


def measure(p, h, backend, device):
    """重建几何、矩阵和模态 / The second solve reuses linear blocks, never a solution."""
    model.Joint._blocks.cache_clear()
    model.modes.cache_clear()
    model.geometry.cache_clear()
    t0 = perf_counter()
    model.geometry(backend=backend, device=device)
    if device.startswith("cuda"):
        import warp as wp

        wp.synchronize_device(device)
    t1 = perf_counter()
    hb = model.problem(p, eo=4, h=h, count=48, backend=backend, device=device)
    t2 = perf_counter()
    q = solve(hb, HZ)
    t3 = perf_counter()
    fresh = hb.with_parameters(n0=p)
    t4 = perf_counter()
    again = solve(fresh, HZ)
    t5 = perf_counter()
    np.testing.assert_allclose(again.numpy(), q.numpy(), atol=1e-10, rtol=1e-9)
    state = contact(hb, q)
    residual = hb.equilibrium(q, hb.scalar(tau * HZ), False)[0].abs().max().item()
    defect = energy(hb, HZ, q)["relative_defect"]
    if not (residual < 1e-9 and defect < 1e-5 and state["loss_uJ"] > 0):
        raise ArithmeticError(f"Unreliable HB response: {residual=}, {defect=}, {state=}")
    return q.numpy(), dict(
        mesh_assembly_ms=1000 * (t1 - t0),
        modes_hb_ms=1000 * (t2 - t1),
        solve_ms=1000 * (t3 - t2),
        total_ms=1000 * (t3 - t0),
        cached_solve_ms=1000 * (t5 - t4),
        axial_jump_um=amplitude(q),
        normal_jump_um=amplitude(q, 1),
        **state,
        residual_N=residual,
        work_defect=defect,
    )


def compare(p, h, methods, repeat=5):
    """首轮预热，随后轮换顺序 / Keep run zero in the raw CSV only."""
    if repeat < 1:
        raise ValueError("repeat must be positive")
    rows, summary = [], []
    for i in range(repeat + 1):
        j = i % len(methods)
        for backend, device in methods[j:] + methods[:j]:
            q, row = measure(p, h, backend, device)
            if not rows:
                ref, base = q, row
            dq = np.linalg.norm(q - ref) / np.linalg.norm(ref)
            dw = abs(row["loss_uJ"] / base["loss_uJ"] - 1)
            ds = max(abs(row[k] - base[k]) for k in ("open", "slip", "stick"))
            if not (dq < 1e-8 and dw < 1e-8 and ds < 1e-8):
                raise ArithmeticError(f"{backend} {device} mismatch: {dq=}, {dw=}, {ds=}")
            case = dict(backend=backend, device=device, Hz=HZ, p_N=p, H=h)
            rows.append(dict(**case, run=i, **row, q_error=dq, loss_error=dw, state_error=ds))
    for backend, device in methods:
        trials = [r for r in rows if r["run"] and (r["backend"], r["device"]) == (backend, device)]
        case = dict(backend=backend, device=device, Hz=HZ, p_N=p, H=h, repeat=repeat)
        for k in trials[0]:
            if k not in case and k != "run":
                reduce = max if k.endswith(("_error", "_defect", "residual_N")) else median
                case[k] = reduce(r[k] for r in trials)
        summary.append(case)
        print(
            f"{backend:5} {device:6} {p:g} N H{h}  total {case['total_ms']:.2f} ms  "
            f"cached HB {case['cached_solve_ms']:.2f} ms  "
            f"err(q) {case['q_error']:.2g}  err(loss) {case['loss_error']:.2g}",
            flush=True,
        )
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warp", action="store_true", help="Include Warp CPU and available CUDA")
    args = parser.parse_args()
    if not MESH.is_file():
        parser.error("Run python -m examples.shroud.geometry --download first")
    methods = [("skfem", "cpu")]
    if args.warp:
        import warp as wp

        methods.append(("warp", "cpu"))
        if wp.is_cuda_available():
            methods.append(("warp", "cuda:0"))
        else:
            print("CUDA unavailable, comparing CPU assembly only.")
    rows, summary = [], []
    for p in PRELOADS:
        for h in ORDERS:
            raw, stats = compare(p, h, methods)
            rows.extend(raw)
            summary.extend(stats)
    write_csv(MESH.parent / "nonlinear_runs.csv", rows)
    write_csv(MESH.parent / "nonlinear_summary.csv", summary)


if __name__ == "__main__":
    main()
