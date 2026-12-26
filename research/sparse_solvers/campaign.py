"""3090 / A40 单卡复测。Print the plan by default, execute one pinned stage at a time."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from research.sparse_solvers.run import record

ROOT = Path(__file__).resolve().parents[2]
# Explicit independent jobs. No downloads, large factorization or automatic escalation.
PLAN = {
    "schur": "schur --nx 24 --width 4 --parts 2 4 8 --loads 3 --repeat 3",
    "contact": "contact_harmonics --repeat 3",
    "ad": "contact_harmonics --backend ad --frequencies 1.4 --amplitudes 1 --repeat 2",
    "contact-large": "contact_harmonics --nodes 5000 --skip-full --frequencies 1.4 --amplitudes 1 --repeat 3",
    "cpu": "elasticity --device cpu --repeat 3",
    "gpu": "elasticity --device cuda --repeat 3",
    "cpu-medium": "elasticity --device cpu --nx 64 --width 10 --manufactured --repeat 3",
    "gpu-medium": "elasticity --device cuda --nx 64 --width 10 --manufactured --repeat 3",
    "cpu-tight": "elasticity --device cpu --nx 64 --width 10 --manufactured --repeat 3 --rtol 1e-12",
    "gpu-tight": "elasticity --device cuda --nx 64 --width 10 --manufactured --repeat 3 --rtol 1e-12",
    "rail": "industrial rail-79841 --methods SuperLU CPU-V GPU-V --width 1 --repeat 3",
    "direct": "industrial rail-79841 --methods SuperLU cuDSS --width 7 --repeat 3",
    "ten": "run ten --methods CPU-DST GPU-DST CPU-Checked GPU-Checked --maxiter 100 --repeat 3",
    "thermal": "m3e Utemp20m --methods GPU-V --trace --interval 8 --maxiter 250",
    "reservoir": "m3e guenda11m --methods GPU-Nodal --trace --interval 8 --maxiter 64",
    "scalar": "m3e guenda11m --methods GPU-V --trace --interval 4 --maxiter 64",
}
# Minimum free GiB for starting the larger stages. Not an upper bound on allocation.
LIMITS = {"ten": (12, 6), "thermal": (58, 17), "reservoir": (58, 17), "scalar": (58, 17)}
EXPECTED = {
    "schur": 36,
    "contact": 108,
    "ad": 12,
    "contact-large": 18,
    "cpu": 12,
    "gpu": 12,
    "cpu-medium": 12,
    "gpu-medium": 12,
    "cpu-tight": 12,
    "gpu-tight": 12,
    "rail": 9,
    "direct": 6,
    "ten": 12,
    "thermal": 1,
    "reservoir": 1,
    "scalar": 1,
}


def available_ram():
    """Linux host and cgroup v2 headroom. A tighter scheduler limit still takes priority."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    line = next(s for s in meminfo.read_text().splitlines() if s.startswith("MemAvailable:"))
    free = int(line.split()[1]) * 1024
    root = Path("/sys/fs/cgroup")
    for item in Path("/proc/self/cgroup").read_text().splitlines():
        if item.startswith("0::/"):
            group = (root / item[4:]).resolve()
            while group == root or root in group.parents:
                limit = group / "memory.max"
                if limit.is_file() and (value := limit.read_text().strip()) != "max":
                    free = min(free, int(value) - int((group / "memory.current").read_text()))
                group = group.parent
    return free / 2**30


def probe():
    """Run in a short-lived process so the probe keeps no CUDA memory."""
    import cupy as cp

    rt = cp.cuda.runtime
    if rt.getDeviceCount() != 1:
        raise RuntimeError("Expose exactly one allocated GPU before starting")
    if (cp.arange(32, dtype=cp.float64) ** 2).sum().item() != 10416:
        raise ArithmeticError("CUDA float64 probe failed")
    free, total = rt.memGetInfo()
    return dict(
        name=rt.getDeviceProperties(0)["name"].decode(),
        capability=cp.cuda.Device().compute_capability,
        free_gib=free / 2**30,
        total_gib=total / 2**30,
        driver_api=rt.driverGetVersion(),
        runtime=rt.runtimeGetVersion(),
        cupy=cp.__version__,
    )


def check_revision(sha):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("rev-parse", "HEAD") != sha or git("status", "--porcelain"):
        raise RuntimeError("Use a clean checkout at the exact 40-character comparison SHA")


def check_results(folder, sha, stage):
    """Completion, warm-up and numerical acceptance are independent."""
    manifests = list(folder.glob("*/run.json"))
    if len(manifests) != 1:
        raise RuntimeError("Expected one child run")
    info = json.loads(manifests[0].read_text(encoding="utf8"))
    if info.get("git") != sha or not info.get("finished"):
        raise RuntimeError("Incomplete run or wrong revision")
    files = [p for p in manifests[0].parent.glob("*.csv") if p.name != "trace.csv"]
    if len(files) != 1:
        raise RuntimeError("Expected one measurement CSV")
    with files[0].open(encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f) if row.get("trial") != "0"]
    if len(rows) != EXPECTED[stage]:
        raise RuntimeError(f"Expected {EXPECTED[stage]} measured rows, found {len(rows)}")
    tolerance = 1e-12 if stage.endswith("-tight") else 1e-8
    misses, outputs = 0, []
    for row in rows:
        second = row.get("scaled_residual", row.get("mismatch", "nan"))
        if not (
            row["passed"] == "True"
            and 0 <= float(row["residual"]) <= tolerance
            and 0 <= float(second) <= tolerance
        ):
            misses += 1
        # A small force residual can hide a large displacement error in a soft mode.
        # 保留输出复核的独立结论。没有测点的算例不计为已核验。
        if row.get("output"):
            error = float(row["output"])
            if not math.isfinite(error) or error < 0:
                raise RuntimeError("Invalid sensor error")
            outputs.append(error)
    if PLAN[stage].split()[0] in ("elasticity", "schur", "industrial") and len(outputs) != len(
        rows
    ):
        raise RuntimeError("Missing sensor errors")
    return dict(
        rows=len(rows),
        misses=misses,
        outputs_checked=len(outputs),
        output_warnings=sum(e > 1e-6 for e in outputs),
        worst_output=max(outputs, default=None),
    )


def execute(stage, sha):
    check_revision(sha)
    args = PLAN[stage].split()
    info = dict(stage=stage, command=PLAN[stage], available_ram_gib=available_ram())
    if any(arg.startswith("GPU-") or arg in ("cuda", "cuDSS") for arg in args):
        data = subprocess.check_output(
            [sys.executable, "-m", "research.sparse_solvers.campaign", "--probe"],
            cwd=ROOT,
            text=True,
        )
        info["gpu"] = json.loads(data)
    if stage in LIMITS:
        ram, vram = LIMITS[stage]
        if (info["available_ram_gib"] or 0) < ram or info["gpu"]["free_gib"] < vram:
            raise RuntimeError(
                f"Require Linux with at least {ram} GiB free RAM and {vram} GiB free VRAM"
            )
    with record(f"campaign-{stage}", info) as folder:
        subprocess.run(
            [sys.executable, "-m", "research.sparse_solvers." + args[0], *args[1:]],
            cwd=ROOT,
            check=True,
            env=dict(os.environ, NHP_RUN_PARENT=str(folder)),
        )
        check_revision(sha)
        summary = check_results(folder, sha, stage)
        (folder / "acceptance.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(summary)
    return 1 if summary["misses"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=PLAN, nargs="?")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", metavar="FULL_SHA", help="Run one stage at a clean revision")
    action.add_argument("--probe", action="store_true", help="Verify one visible CUDA device")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe()))
    elif args.execute is not None:
        if not args.stage:
            parser.error("Choose exactly one stage")
        return execute(args.stage, args.execute)
    else:
        for key, cmd in PLAN.items():
            if args.stage in (None, key):
                print(f"{key:14} python -m research.sparse_solvers.{cmd}")


if __name__ == "__main__":
    sys.exit(main())
