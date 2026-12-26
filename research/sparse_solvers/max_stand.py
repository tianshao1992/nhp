"""MAX 机床立柱，停机首小时 / Stationary first hour of the MAX stand.

CRC/TR 96 (TU Dresden), Model of a machine tool stand, v1.0, CC BY 4.0.
https://doi.org/10.5281/zenodo.10039696

Run download() once. The unmodified matrices stay in the local input cache.
RUNME.m, MAX_stand_input.m and MAX_constants.m specify the equations below.
The state is a temperature rise from 20 °C. These are simulated port averages.
"""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.linalg import splu

from nhp.tools.Results import write_csv
from research.sparse_solvers.industrial_data import FOLDER
from research.sparse_solvers.run import record
from research.sparse_solvers.solvers import CHECKED, backend

URL = "https://zenodo.org/api/records/10039696/files"
FILES = {
    "maxStandSA1_n25872m10q10.mat": "c89e42d8c9a82f1f4548b610a6327998326761c5e0f1b9155f41a8724972f4b1",
    "maxStandSA2_n39527m30q30.mat": "1382f3ed4cecad187598f05639c303c68d0d3ff98e65f84f8ff8494b6207d5b4",
    "maxStandSA3_n13551m6q6.mat": "238c8fd719590b2aff85825803fe226390feb7550c4bc5084b8d71b0f5a4c0c3",
    "maxStandSA4_n4813m23q23.mat": "6b0ef13ae06524ff1fe2622d203ae5d7696e3a5df68b0ce47f91f8881e21d568",
}
DT = 10  # seconds
AIR = (9, 9, 1, 0)  # Zero-based convection ports of base, stand, motor and spindle.
AIR_FLUX = 10 * 3.405  # W/m², convection from ambient at 23.405 °C before surface losses.


def _check(name, data):
    if sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"SHA-256 mismatch for {name}")


def download():
    """显式下载并校验 / Fetch only the four MATLAB matrices on request."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = FOLDER / name
        if path.is_file():
            _check(name, path.read_bytes())
            continue
        with urlopen(f"{URL}/{name}/content", timeout=90) as response:
            data = response.read()
        _check(name, data)
        path.write_bytes(data)


@dataclass
class _Part:
    lhs: sparse.csr_matrix
    mass: sparse.csr_matrix
    load: sparse.csr_matrix
    sensor: sparse.csr_matrix


def _parts():
    for index, name in enumerate(FILES):
        data = (FOLDER / name).read_bytes()
        _check(name, data)
        m = loadmat(BytesIO(data))
        # A_eff includes the floor only for the base. 地面与空气分别采用 100 和 10。
        if index == 0:
            a = m["A"] - 100 * m["A1"] - 10 * m["A2"]
        else:
            a = m["A"] - 10 * m["A1"]
        lhs = (m["E"] - DT * a).tocsr()
        lhs.sort_indices()
        yield _Part(lhs, m["E"].tocsr(), m["B"].tocsr(), m["C"].tocsr())


def systems():
    """首步 / Yield (name, E − Δt A_eff, Δt B u₀, C) at zero initial temperature rise."""
    for i, part in enumerate(_parts()):
        b = DT * AIR_FLUX * part.load[:, AIR[i]].toarray()
        yield f"max-sa{i + 1}", part.lhs, b, part.sensor


def _inputs(y):
    """First hour at rest. 四个部件同时使用上一步的端口温度，热流密度成对反号。"""
    u = tuple(np.zeros_like(t) for t in y)
    for ports, air in zip(u, AIR, strict=True):
        ports[air] = AIR_FLUX

    def contact(i, p, j, q, h):
        flux = h * (y[j][q] - y[i][p])
        u[i][p], u[j][q] = flux, -flux

    for i, count in ((0, 3), (1, 4)):
        for pair in range(count):
            contact(i, 2 * pair, i, 2 * pair + 1, 10)
    contact(0, 6, 2, 0, 1000)  # base / motor
    contact(0, 7, 1, 8, 1000)  # base / stand
    contact(2, 4, 3, 22, 100)  # toothed belt
    # At zero speed the published bearing correlation uses the 10 rpm lower bound.
    contact(2, 5, 3, 1, 143.70134698022508)
    return u


def _model(steps, rtol, maxiter):
    if not 1 <= steps <= 3600 // DT:
        raise ValueError("Use 1 to 360 steps within the first hour")
    if not 0 < rtol < 1 or maxiter < 1:
        raise ValueError("Require 0 < rtol < 1 and positive maxiter")
    return list(_parts())


def _advance(parts, steps, method, rtol, maxiter, stats):
    """Prepare each part once. 每一时间步只更换载荷，迭代法从零开始。"""
    start = perf_counter()
    with ExitStack() as stack:
        solvers = []
        for p in parts:
            if method == "SuperLU":
                # Pinned SPD matrices only. 默认行选主元会显著增大填充。
                lu = splu(
                    p.lhs.tocsc(),
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                    options={"SymmetricMode": True},
                )
                solvers.append((lu.solve, True))
            else:
                solvers.append(stack.enter_context(backend(p.lhs, 1, method)))
        scales = [1 / np.sqrt(p.lhs.diagonal()) for p in parts] if method in CHECKED else []
        stats["scaled_residual"] = 0.0 if scales else None
        stats["setup_ms"] = 1000 * (perf_counter() - start)
        elapsed = 0.0
        iterations = capped = 0
        x = [np.zeros(p.lhs.shape[0]) for p in parts]
        y = tuple(p.sensor @ t for p, t in zip(parts, x, strict=True))
        for step in range(1, steps + 1):
            u = _inputs(y)
            residual = []
            for i, p in enumerate(parts):
                b = p.mass @ x[i] + DT * (p.load @ u[i])
                solve, direct = solvers[i]
                before = perf_counter()
                if direct:
                    x[i] = solve(b)
                else:
                    x[i], it = solve(b, rtol, maxiter)
                    iterations += it
                    capped += int(it == maxiter)
                elapsed += perf_counter() - before
                defect = b - p.lhs @ x[i]
                r = np.linalg.norm(defect) / np.linalg.norm(b)
                if scales:
                    s = scales[i]
                    scaled = np.linalg.norm(s * defect) / np.linalg.norm(s * b)
                    if not np.isfinite(scaled):
                        raise ArithmeticError(f"Invalid scaled residual at step {step}, SA{i + 1}")
                    stats["scaled_residual"] = max(stats["scaled_residual"], scaled)
                if not np.isfinite(r):
                    raise ArithmeticError(f"Nonfinite residual at step {step}, SA{i + 1}")
                residual.append(r)
            y = tuple(p.sensor @ t for p, t in zip(parts, x, strict=True))
            yield step * DT, u, tuple(t.copy() for t in y), max(residual)
        stats.update(solve_ms=elapsed * 1000, iterations=iterations, capped=capped)


def trace(steps=3, method="SuperLU", *, rtol=1e-8, maxiter=1500):
    """Yield seconds, applied inputs, new outputs and worst relative residual.

    Backward Euler inside each part, explicit heat exchange across ports.
    仅覆盖停机阶段。3600 秒后进给速度、摩擦热和环境温度均发生变化。
    """
    parts = _model(steps, rtol, maxiter)
    yield from _advance(parts, steps, method, rtol, maxiter, {})


def _air(y):
    return {f"sa{i + 1}_air_k": y[i][port] for i, port in enumerate(AIR)}


def _reference_row(seconds, u, y, residual):
    # u is applied over (seconds − DT, seconds], y is sampled at the end.
    return dict(
        seconds=seconds,
        **_air(y),
        base_motor_w_m2=u[0][6],
        base_stand_w_m2=u[0][7],
        residual=residual,
        **{f"sa{i}_y{j}_k": t for i, ports in enumerate(y, 1) for j, t in enumerate(ports, 1)},
    )


def _history(rows):
    return np.vstack([np.hstack(u) for _, u, _, _ in rows]), np.vstack(
        [np.hstack(y) for _, _, y, _ in rows]
    )


def bench(methods, steps=360, repeat=3, *, rtol=1e-8, maxiter=1500, output=None):
    """Trial 0 warms each backend. 计时包含耦合步进、真残差复算和释放。

    Excludes loading, the separate SuperLU trajectory and comparison to it.
    The only variable inputs in the first hour are contact heat fluxes.
    """
    if not methods or repeat < 1:
        raise ValueError("Choose at least one method and one repeat")
    parts = _model(steps, rtol, maxiter)
    ref = list(_advance(parts, steps, "SuperLU", rtol, maxiter, {}))
    if max(row[3] for row in ref) > 1e-11:
        raise ArithmeticError("Check MAX stand reference")
    if output is not None:
        write_csv(output / "max_stand_reference.csv", [_reference_row(*row) for row in ref])
    ref_inputs, ref_outputs = _history(ref)
    for trial in range(repeat + 1):
        j = trial % len(methods)
        for method in methods[j:] + methods[:j]:
            stats = dict(method=method, trial=trial, steps=steps, rtol=rtol, maxiter=maxiter)
            start = perf_counter()
            result = list(_advance(parts, steps, method, rtol, maxiter, stats))
            stats["total_ms"] = 1000 * (perf_counter() - start)
            residual = max(row[3] for row in result)
            # Compare all applied fluxes and all 69 sensor outputs, including transient extrema.
            inputs, outputs = _history(result)
            yield dict(
                **stats,
                residual=residual,
                passed=bool(
                    residual <= rtol and (method not in CHECKED or stats["scaled_residual"] <= rtol)
                ),
                sensor_error_k=np.max(np.abs(outputs - ref_outputs)),
                flux_error_w_m2=np.max(np.abs(inputs - ref_inputs)),
                **_air(result[-1][2]),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch and verify inputs only")
    parser.add_argument("--methods", nargs="+", default=["SuperLU"])
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=1500)
    args = vars(parser.parse_args())
    if args.pop("download"):
        download()
        return
    with record("max_stand", args) as output:
        rows = []
        for row in bench(**args, output=output):
            print(
                f"{row['method']} {row['trial']}  {row['total_ms']:.2f} ms  "
                f"r={row['residual']:.2e}  dT={row['sensor_error_k']:.2e} K",
                flush=True,
            )
            rows.append(row)
            write_csv(output / "max_stand.csv", rows)


if __name__ == "__main__":
    main()
