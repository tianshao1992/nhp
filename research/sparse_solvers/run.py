"""Compare SPD systems. 运行后按真实残差过滤，再比较整轮耗时中位数。"""

import argparse
import json
import os
import platform
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import mkdtemp
from time import sleep

import numpy as np

from nhp.tools.Results import write_csv
from research.sparse_solvers.solvers import measure
from research.sparse_solvers.systems import clustered, grid, interior, weak_mode

FOLDER = Path(__file__).parent / "results"
CPU = ["CPU-CG", "CPU-J", "Torch-J-8"]


@contextmanager
def record(label, settings):
    """One output directory per experiment. 中断时保留已完成的行和未完成标记。"""
    parent = Path(os.environ.get("NHP_RUN_PARENT", FOLDER / "runs"))
    parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    folder = Path(mkdtemp(dir=parent, prefix=f"{now:%Y%m%dT%H%M%SZ}-{label}-"))
    print(f"Run: {folder}", flush=True)
    packages = {}
    for name in (
        "numpy",
        "scipy",
        "torch",
        "pyamg",
        "scikit-fem",
        "indexed-bzip2",
        "cupy",
        "cupy-cuda12x",
        "cupy-cuda13x",
        "nvmath-python",
        "nvidia-cudss-cu12",
        "nvidia-cudss-cu13",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    info = dict(
        started=now.isoformat(),
        task=label,
        settings=settings,
        git=revision,
        python=platform.python_version(),
        platform=platform.system(),
        packages=packages,
        threads={
            name: os.getenv(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    )
    path = folder / "run.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf8")
    yield folder
    # Completion says nothing about convergence. 每条记录单独验收。
    info["finished"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(info, indent=2), encoding="utf8")


def cases(group):
    if group == "spectrum":
        yield clustered()
        for kind in ("shift", "units", "penalty", "poisson", "near"):
            yield grid(100, kind=kind)
    elif group == "fem":
        for name in ("shroud", "rotor"):
            yield interior(name)
    elif group == "scale":
        for n in (100, 316, 1000):
            yield grid(n)
        yield grid(46, 3)
    elif group == "many":
        for width in (1, 8):
            yield grid(316, kind="poisson", columns=width)
            yield interior("shroud", width)
    elif group == "large":
        yield grid(215, 3)
    elif group in ("ten", "ten-poisson"):
        yield grid(219, 3, kind="shift" if group == "ten" else "poisson", manufactured=True)
    elif group == "device":
        yield grid(100)
        yield grid(1000)
        for width in (1, 8):
            yield grid(316, kind="poisson", columns=width)
        yield interior("shroud")
        yield interior("rotor")
    elif group == "volume":
        yield grid(68, 3, kind="poisson")
    elif group == "refined":
        yield grid(1000, kind="poisson")
    elif group == "accuracy":
        yield weak_mode()
    else:
        raise ValueError(group)


def bench(system, methods, repeat=3, maxiter=1500, rtol=1e-8, *, cooldown=0.0, modes=None):
    if not methods or repeat < 1:
        raise ValueError("Choose at least one method and one repeat")
    if not 0 <= cooldown < np.inf:
        raise ValueError("Expected a finite nonnegative cooldown")
    residual = np.linalg.norm(system.a @ system.reference - system.b, axis=0)
    if not np.all(residual <= 1e-7 * np.linalg.norm(system.b, axis=0)):
        raise ArithmeticError(f"Check reference for {system.name}")
    for trial in range(repeat + 1):
        j = trial % len(methods)
        for method in methods[j:] + methods[:j]:
            r = measure(system, method, trial, maxiter=maxiter, rtol=rtol, modes=modes)
            print(
                f"{system.name} x{r['columns']} {trial} {method:<12} {r['total_ms']:9.2f} ms "
                f"{r['steps']:6} it  r={r['residual']:.2e}  e={r['forward']:.2e}  "
                f"{'OK' if r['passed'] else 'MISS'}",
                flush=True,
            )
            yield r
            if cooldown and (method.startswith("GPU-") or method == "cuDSS"):
                sleep(cooldown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=[
            "spectrum",
            "scale",
            "fem",
            "many",
            "large",
            "ten",
            "ten-poisson",
            "device",
            "volume",
            "accuracy",
            "refined",
        ],
    )
    parser.add_argument("--methods", nargs="+", default=CPU)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=1500)
    parser.add_argument("--cooldown", type=float, default=0.0, help="Rest after GPU runs (s)")
    args = parser.parse_args()
    if args.group.startswith("ten"):
        with record(args.group, vars(args)) as directory:
            solve_group(args, directory / "box.csv")
    else:
        solve_group(args, FOLDER / f"{args.group}.csv")


def solve_group(args, path):
    rows = []
    for system in cases(args.group):
        for tol in (1e-8, 1e-10, 1e-12) if args.group == "accuracy" else (1e-8,):
            for r in bench(
                system, args.methods, args.repeat, args.maxiter, tol, cooldown=args.cooldown
            ):
                rows.append(r)
                write_csv(path, rows)


if __name__ == "__main__":
    main()
