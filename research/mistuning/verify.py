"""Rotor 67 全阶复核 / Ordered, resumable physical residual checks for the stationary model."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from nhp.fem import mistuning
from nhp.fem.mistuning import sweep
from research.full_annulus import td45
from research.mistuning import full, reduction, rotor67
from research.mistuning.full import balance, static_inverse
from research.mistuning.reduction import reduce
from research.mistuning.rotor67 import sector
from research.sector_mesh import h20

HERE = Path(__file__).parent / "results"
CHECKS = [367.88, 370.54, 359.0, 381.0, 392.0, 503.76, 534.76, 553.76, 737.8]


def grid(dense):
    if not dense:
        return CHECKS
    values = np.r_[
        np.linspace(350, 400, 501), np.linspace(503.76, 553.76, 101), np.linspace(700, 780, 401)
    ]
    return list(dict.fromkeys(CHECKS + np.round(values, 6).tolist()))


def setup(solver):
    source = hashlib.sha256()
    for module in (mistuning, td45, rotor67, h20, reduction, full):
        source.update(Path(module.__file__).read_text(encoding="utf8").encode())
    source.update(Path(__file__).read_text(encoding="utf8").encode())
    return dict(
        solver=solver,
        eo=2,
        loss=0.01,
        tol=1e-6,
        archive=td45.ARCHIVE_SHA,
        source=source.hexdigest(),
        packages={key: version(key) for key in ("numpy", "scipy", "scikit-fem")},
    )


def run(path, *, solver, dense=False):
    """One output file per setup. Continue only under identical inputs and code."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    config = setup(solver)
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            if record["setup"] != config:
                raise ValueError("Different setup. Choose another output path.")
            done.add((record["hz"], record["correct"]))
    jobs = [(CHECKS[0], False)] + [(h, True) for h in grid(dense)]
    jobs = [j for j in jobs if j not in done]
    if not jobs:
        return
    model, delta = sector()
    start = perf_counter()
    basis, free = reduce(model, len(delta), solver=solver)
    print(f"Reduced basis: {basis.lam.size} coordinates in {perf_counter() - start:.3f} s")
    system = basis.system(delta, config["eo"])
    predicted = sweep(*system, [j[0] for j in jobs], config["loss"])
    start = perf_counter()
    with (
        static_inverse(model, len(delta), solver) as solve,
        path.open("a", encoding="utf8") as file,
    ):
        print(f"Static factorizations: {perf_counter() - start:.3f} s")
        for (hz, correct), pred in zip(jobs, predicted, strict=True):
            start = perf_counter()
            check = balance(
                model,
                basis,
                free,
                solve,
                delta,
                config["eo"],
                hz,
                config["loss"],
                tol=config["tol"],
                correct=correct,
            )
            elapsed = perf_counter() - start
            error = None
            if check.converged and np.linalg.norm(check.tips) > 0:
                error = float(np.linalg.norm(pred - check.tips) / np.linalg.norm(check.tips))
            tips = check.tips if np.isfinite(check.tips).all() else None
            row = dict(
                setup=config,
                hz=hz,
                correct=correct,
                seconds=elapsed,
                residuals=[r if np.isfinite(r) else None for r in check.residuals],
                converged=check.converged,
                relative_error=error,
                real=tips.real.tolist() if tips is not None else None,
                imag=tips.imag.tolist() if tips is not None else None,
            )
            print(json.dumps(row, allow_nan=False), file=file, flush=True)
            print(
                hz,
                correct,
                check.converged,
                len(check.residuals) - 1,
                check.residuals[-1],
                error,
                elapsed,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "stationary.jsonl")
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument(
        "--dense", action="store_true", help="Long full-order sweep, about 1000 points"
    )
    args = parser.parse_args()
    run(args.output, solver=args.solver, dense=args.dense)
