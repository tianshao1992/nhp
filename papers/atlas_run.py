"""Run paper entry points on a clean source snapshot. No paper pages or saved outputs."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

THREAD_VARS = (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
MESH = "research/sector_mesh/results/simple_blade_disc.inp"
PIN = "2c4b7877606e72f0af8eb49cde09d8201196cbebd4e5aeef66f4b824eeb6f132"
INCLUDE = [
    ":(glob)nhp/**/*.py",
    ":(glob)papers/**/*.py",
    "demo/cubic_isola.py",
    "papers/catalog.csv",
    "papers/2003_friction_interface/paper.csv",
    "papers/comparison.html.in",
    ":(glob)papers/*/README.md",
    ":(glob)papers/*/comparison.csv",
    ":(exclude,glob)papers/*/results/**",
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(src):
    with (src / "papers/catalog.csv").open(encoding="utf-8-sig", newline="") as f:
        papers = list(csv.DictReader(f))
    names = [r["folder"] for r in papers]
    require(len(names) == len(set(names)) > 0, "Duplicate or absent catalog entry")
    require(
        set(names) == {p.name for p in (src / "papers").glob("[0-9]*") if p.is_dir()},
        "Paper directories differ from catalog",
    )
    result = []
    for row in papers:
        name = row["folder"]
        require(re.fullmatch(r"[0-9]{4}_[a-z0-9_]+", name), name)
        base = src / "papers" / name
        has_run = (base / "run.py").is_file()
        has_fem = (base / "fem.py").is_file()
        require(has_run or has_fem, name)
        require(has_run == (row["kind"] in ("方法", "复算")), row["kind"])
        if has_fem:
            require((base / "comparison.csv").is_file(), name)
            result.append((name, "fem", ["papers.fem", "--paper", name]))
        if has_run:
            args = [f"papers.{name}.run"]
            if name == "2019_high_energy_rubbing" and '"--workers"' in (base / "run.py").read_text(
                encoding="utf8"
            ):
                args += ["--workers", "1"]
            result.append((name, "run", args))
    return result


def prepare(repo, ref, root, mesh, scope="all"):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    revision = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    require(re.fullmatch("[0-9a-f]{40}", revision), "Expected a full commit")
    require(digest(mesh) == PIN, "Unrecognized public H8 mesh")
    raw = git("archive", "--format=zip", revision, "--", *INCLUDE)
    root.mkdir(parents=True, exist_ok=False)
    src = root / "src"
    src.mkdir()
    sources = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as package:
        require(package.comment.decode() == revision, "Archive/commit mismatch")
        for member in package.infolist():
            if member.is_dir():
                continue
            p = src / member.filename
            require(
                p.resolve().is_relative_to(src.resolve())
                and "results" not in p.relative_to(src).parts
                and member.filename.endswith((".py", ".in", ".md", ".csv")),
                member.filename,
            )
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(package.read(member))
            sources[member.filename] = digest(p)
    cache = src / MESH
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(mesh.read_bytes())
    require(digest(cache) == PIN, "Mesh copy changed")
    sources[MESH] = PIN
    require(scope in ("all", "fem", "run"), scope)
    plan = [x for x in inventory(src) if scope in ("all", x[1])]
    save(
        root / "plan.json",
        {"revision": revision, "sources": sources, "scope": scope, "plan": plan, "utc": now()},
    )
    return revision, plan


def serial_environment(root):
    env = os.environ.copy()
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    env.update({k: "1" for k in THREAD_VARS})
    env.update(
        MPLBACKEND="Agg",
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        MPLCONFIGDIR=str(root / "mpl-cache"),
    )
    return env


def check_environment(src, env):
    checked = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-c",
            """
import json,sys,platform,os
import nhp,numpy,scipy,torch,matplotlib,skfem
from pathlib import Path
if os.environ.get("NHP_ATLAS_THREADPOOLCTL"):
    sys.path.append(os.environ["NHP_ATLAS_THREADPOOLCTL"])
from threadpoolctl import threadpool_info
assert Path(nhp.__file__).resolve().parent == Path.cwd()/'nhp'
assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
info = threadpool_info()
assert all(t['num_threads'] == 1 for t in info), info
print(json.dumps(dict(os=platform.platform(),python=sys.version,threads=[
  [t['internal_api'],t['num_threads']] for t in info],cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],
  versions={m.__name__:m.__version__ for m in (numpy,scipy,torch,matplotlib,skfem)})))
""",
        ],
        cwd=src,
        env=env,
    )
    return json.loads(checked)


def execute(root, revision, plan):
    env = serial_environment(root)
    src = root / "src"
    logs = root / "logs"
    logs.mkdir()
    save(root / "platform.json", check_environment(src, env))
    order = sorted(plan, key=lambda row: (row[1] != "fem", row[0]))
    errors = []
    for i, (name, mode, args) in enumerate(order, 1):
        label = f"{name}.{mode}"
        print(f"{now()}  {i}/{len(order)} {label}", flush=True)
        directory = src / "papers" / name / "results"
        if mode == "fem":
            directory /= "fem"
        require(not list(directory.glob("*.*")), f"Expected clean output {directory}")
        path = logs / f"{label}.log"
        rec = dict(case=name, mode=mode, revision=revision, args=args, utc=now())
        begin = time.perf_counter()
        with path.open("xb") as log:
            job = subprocess.run(
                [sys.executable, "-B", "-u", "-m", *args],
                cwd=src,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed = time.perf_counter() - begin
        files = {p.name: digest(p) for p in sorted(directory.glob("*")) if p.is_file()}
        rec.update(
            seconds=elapsed,
            exit_code=job.returncode,
            files=files,
            log_sha256=digest(path),
            finished=now(),
        )
        save(logs / f"{label}.json", rec)
        if job.returncode or not files:
            errors.append(label)
        print(f"  exit {job.returncode}, {elapsed:.3f} s, {len(files)} files", flush=True)
    save(
        root / "status.json",
        {"revision": revision, "errors": errors, "count": len(order), "utc": now()},
    )
    return bool(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, required=True, help="New local directory outside the repository"
    )
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--ref", default="HEAD")
    p.add_argument("--mesh", type=Path)
    p.add_argument("--scope", choices=("all", "fem", "run"), default="all")
    opts = p.parse_args()
    repo = opts.repo.resolve()
    output = opts.output.resolve()
    require(not output.is_relative_to(repo), "Write results outside the repository")
    revision, plan = prepare(repo, opts.ref, output, opts.mesh or (repo / MESH), opts.scope)
    print(revision, len(plan), flush=True)
    raise SystemExit(int(execute(output, revision, plan)))


if __name__ == "__main__":
    main()
