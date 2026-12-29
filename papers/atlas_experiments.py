"""Run the independent research entry points omitted by papers.run and papers.fem.

Each process gets its own source snapshot. Never share cached curves between studies.
Only original example modules are run. Readers, figure reproduction tools, geometry
already run inside 2010.fem and helpers already run inside 2006.run are excluded.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .atlas_audit import load
from .atlas_run import (
    MESH,
    PIN,
    check_environment,
    digest,
    now,
    prepare,
    require,
    save,
    serial_environment,
)

EXPERIMENTS = {
    "2003_friction_interface": """
        installation fit_sensitivity stiffness mixed normal_shooting period_doubling
        period_four friction_replay friction_shooting friction_boundary
    """,
    "2006_direct_resonance": "distributed continuous",
    "2010_reduced_frf": "refinement",
    "2011_multiparametric_peaks": "pressure",
    "2018_instability_boundary": """
        bloch branch_resolution distributed_folds full_symmetry symmetry symmetry_arcs
        jenkins_feedback jenkins_modes jenkins_ring jenkins_impulse jenkins_jumps
        jenkins_budget mesh_folds port_folds work_sensitivity winding projected_winding
        mesh_symmetry critical_winding
    """,
    "2020_blade_root_joint": "patches",
}
FOLDERS = {k: p for p, names in EXPERIMENTS.items() for k in names.split()}
ARGS = {
    "distributed": "--minimum --locus",
    "port_folds": "--compare all",
    "pressure": "--neighbors",
    "jenkins_modes": "--count 4 6",
    "jenkins_impulse": "--orders",
    "period_four": "--orders 12 28 60",
}
# Put the two largest sparse solves last. Leave logs from the small examples available.
ORDER = """
    jenkins_feedback installation stiffness mixed normal_shooting period_doubling
    period_four distributed refinement pressure patches bloch jenkins_modes jenkins_budget
    jenkins_impulse jenkins_jumps jenkins_ring friction_replay friction_boundary
    friction_shooting fit_sensitivity continuous work_sensitivity branch_resolution
    distributed_folds port_folds mesh_folds full_symmetry symmetry symmetry_arcs
    winding projected_winding mesh_symmetry critical_winding
""".split()
STDOUT = {k for k in FOLDERS if k.startswith("jenkins_")}


def plan(names=None):
    require(len(ORDER) == len(set(ORDER)) and set(ORDER) == set(FOLDERS), "Invalid ordering")
    chosen = ORDER if names is None else names
    require(
        len(set(chosen)) == len(chosen) > 0 and set(chosen) <= set(ORDER),
        "Unknown or duplicate study",
    )
    return {k: [f"papers.{FOLDERS[k]}.{k}", *ARGS.get(k, "").split()] for k in chosen}


def verify_source(src, meta):
    files = meta["sources"]
    require(files[MESH] == PIN, "Wrong H8 input")
    for name, sha in files.items():
        p = src / name
        require(
            p.resolve().is_relative_to(src.resolve())
            and (
                name == MESH
                or (
                    "results" not in p.relative_to(src).parts
                    and p.suffix in (".py", ".md", ".in", ".csv")
                )
            )
            and digest(p) == sha,
            f"Unexpected input: {name}",
        )


def outputs(src, k, meta):
    verify_source(src, meta)
    result = {}
    out = src / "papers" / FOLDERS[k] / "results/fem"
    for p in src.rglob("*"):
        if not p.is_file() or p.relative_to(src).as_posix() in meta["sources"]:
            continue
        require(p.parent == out and p.suffix in (".png", ".csv"), f"Unexpected output {p}")
        result[p.name] = digest(p)
    return result


def run_case(root, meta, env, k, args):
    print(f"{now()} {k} {' '.join(args[1:])}", flush=True)
    base = root / k
    base.mkdir()
    src = base / "src"
    shutil.copytree(root / "inputs/src", src)
    require(not outputs(src, k, meta), f"Unexpected data in {k}")
    rec = {
        "revision": meta["revision"],
        "study": k,
        "paper": FOLDERS[k],
        "args": args,
        "utc": now(),
    }
    start = time.perf_counter()
    log = base / "stdout.log"
    with log.open("xb") as stream:
        process = subprocess.run(
            [sys.executable, "-B", "-u", "-m", *args],
            cwd=src,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter() - start
    files = outputs(src, k, meta)
    ok = process.returncode == 0 and (
        log.stat().st_size > 0 if k in STDOUT else any(f.endswith(".csv") for f in files)
    )
    rec.update(
        seconds=elapsed,
        files=files,
        log_sha256=digest(log),
        finished=now(),
        exit_code=process.returncode,
        ok=ok,
    )
    save(base / "receipt.json", rec)
    print(f"  exit {process.returncode}, {elapsed:.3f} s, {len(files)} files", flush=True)
    return ok


def execute(root, jobs):
    meta = load(root / "inputs/plan.json")
    src = root / "inputs/src"
    verify_source(src, meta)
    for k in jobs:
        require(f"papers/{FOLDERS[k]}/{k}.py" in meta["sources"], f"Missing module: {k}")
    env = serial_environment(root)
    save(root / "platform.json", check_environment(src, env))
    save(root / "jobs.json", jobs)
    errors = []
    for k, args in jobs.items():
        if not run_case(root, meta, env, k, args):
            errors.append(k)
    save(
        root / "status.json",
        {"revision": meta["revision"], "count": len(jobs), "errors": errors, "utc": now()},
    )
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--only", nargs="+", choices=ORDER)
    opts = parser.parse_args()
    repo, root = opts.repo.resolve(), opts.output.resolve()
    require(
        not root.is_relative_to(repo) and not root.exists(),
        "Supply a new external output directory",
    )
    jobs = plan(opts.only)
    prepare(repo, opts.ref, root / "inputs", opts.mesh or (repo / MESH))
    raise SystemExit(int(execute(root, jobs)))


if __name__ == "__main__":
    main()
