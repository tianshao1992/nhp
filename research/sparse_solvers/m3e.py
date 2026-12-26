"""Native M³E SPD matrices. 原始算子，固定种子的制造解；大文件需显式下载。

M³E Matrix Collection, Padova. https://www.dmsa.unipd.it/~janna/Matrices/
"""

import argparse
import bz2
import hashlib
import json
import tarfile
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
from scipy import sparse

from nhp.fem import PCG, pardiso64, pardiso_memory
from nhp.tools.Results import write_csv
from research.sparse_solvers.industrial_data import verified_input, verify_file
from research.sparse_solvers.m3e_io import read_coo
from research.sparse_solvers.run import bench, record
from research.sparse_solvers.solvers import CHECKED, PRECONDITIONER, errors
from research.sparse_solvers.systems import System

URL = "https://www.dmsa.unipd.it/~janna/Matrices/"
CASES = {
    "Utemp20m": (
        "Utemp20m.coo.bz2",
        (20_113_744, 242_765_052),
        "17364604c19136b4c3742646987861bd9f47cd09601c2b2c93724f1725cb971c",
    ),
    "guenda11m": (
        "guenda11m.tar.bz2",
        (11_452_398, 512_484_300),
        "4a6996ad87fbe889ad944cfdbacdfb3cedcc639941ae81a736ffeb6a6a7e46d0",
    ),
}


@contextmanager
def _stream(path, workers):
    if workers > 1:
        import indexed_bzip2

        stream = indexed_bzip2.open(str(path), parallelization=workers)
    else:
        stream = bz2.open(path, "rb")
    with stream:
        if path.name.endswith(".tar.bz2"):
            with tarfile.open(fileobj=stream, mode="r|", bufsize=1 << 20) as archive:
                for entry in archive:
                    if entry.isfile() and entry.name == "guenda11m/guenda11m.coo":
                        with archive.extractfile(entry) as member:
                            yield member
                        return
                raise ValueError("Missing guenda11m COO member")
        else:
            yield stream


def _prepare(path, cache, shape, workers):
    """Only publish the local cache after all records and both triangles agree."""

    def report(done, total):
        if done % (1 << 24) == 0 or done == total:
            print(f"COO {done:,} / {total:,}", flush=True)

    with _stream(path, workers) as stream:
        a = read_coo(stream, shape, progress=report)
    a.eliminate_zeros()
    print(f"Verified {a.shape[0]:,} equations, {a.nnz:,} nonzero entries", flush=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        data = Path(tmp) / "csr"
        data.mkdir()
        hashes = {}
        for key in ("indptr", "indices", "data"):
            file = data / f"{key}.npy"
            np.save(file, getattr(a, key))
            with file.open("rb") as f:
                hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
        (data / "sha256.json").write_text(json.dumps(hashes), encoding="utf8")
        data.rename(cache)


def matrix(case, *, workers=1):
    name, shape, digest = CASES[case]
    path = verified_input(name, URL + name, digest)
    cache = path.parent / f"{case}-{digest[:12]}.csr"
    if not cache.exists():
        _prepare(path, cache, shape, workers)
    hashes = json.loads((cache / "sha256.json").read_text(encoding="utf8"))
    arrays = []
    for key in ("data", "indices", "indptr"):
        file = cache / f"{key}.npy"
        verify_file(file, hashes[key])
        arrays.append(np.load(file, mmap_mode="r", allow_pickle=False))
    return sparse.csr_matrix(tuple(arrays), shape=(shape[0], shape[0]), copy=False)


def manufactured(case, a, shift=0.0, *, seed=42):
    """A + τ diag(A) is a separate conditioning experiment. τ=0 preserves A."""
    if not 0 <= shift < np.inf:
        raise ValueError("Expected a nonnegative diagonal shift")
    if shift:
        a = a.copy()
        a.setdiag((1 + shift) * a.diagonal())
    x = np.random.default_rng(seed).standard_normal((a.shape[0], 1))
    label = case if shift == 0 else f"{case}+{shift:g}D"
    return System(label, a, a @ x, x)


def diagnose(system, args, directory):
    """Reuse one factor or hierarchy, one load at a time. Include deliberate pauses."""
    samples, rows = [], []
    method = f"PARDISO64-{args.direct}" if args.direct else args.methods[0]
    file = directory / ("direct.csv" if args.direct else "diagnostic.csv")

    def sample(step, residual):
        nonlocal waited
        if step % args.interval:
            return
        samples.append(
            dict(
                seed=seed,
                step=step,
                recursive=residual,
                elapsed=perf_counter() - start,
                paused=waited,
            )
        )
        print(f"{seed} {step} recursive={residual:.3g}", flush=True)
        write_csv(directory / "trace.csv", samples)
        if args.pause and step < args.maxiter and residual > args.rtol:
            before = perf_counter()
            sleep(args.pause)
            waited += perf_counter() - before

    start = perf_counter()
    if args.direct:
        context = pardiso64(system.a, threads=args.direct, max_peak_kb=args.budget_kb)
    else:
        context = nullcontext(
            PCG(
                system.a,
                cuda=method.startswith("GPU"),
                preconditioner=PRECONDITIONER[method.split("-")[1]],
            )
        )
    with context as solver:
        setup = perf_counter() - start
        print(f"Setup {setup:.2f} s", flush=True)
        for seed in range(42, 42 + args.loads):
            if seed != 42:
                # Same operator (including any shift). Build the new RHS outside timing.
                system = manufactured(system.name, system.a, seed=seed)
            waited = 0.0
            steps = restarts = 0
            accepted = True
            start = perf_counter()
            if args.direct:
                x = solver(system.b)
            else:
                out = solver.solve(
                    system.b[:, 0], maxiter=args.maxiter, rtol=args.rtol, callback=sample
                )
                x, steps, restarts, accepted = (
                    out.x[:, None],
                    out.steps,
                    out.restarts,
                    out.converged,
                )
            elapsed = perf_counter() - start
            values = errors(system, x)
            rows.append(
                dict(
                    case=system.name,
                    n=len(x),
                    nnz=system.a.nnz,
                    method=method,
                    seed=seed,
                    steps=steps,
                    restarts=restarts,
                    setup_s=setup,
                    solve_s=elapsed,
                    paused_s=waited,
                    release_s=0.0,
                    total_s=setup + elapsed,
                    passed=bool(
                        accepted and max(values["residual"], values["scaled_residual"]) <= args.rtol
                    ),
                    **values,
                )
            )
            setup = 0.0
            write_csv(file, rows)
            print(rows[-1], flush=True)
        before_exit = perf_counter()
    if args.direct:
        release = perf_counter() - before_exit
        rows[-1]["release_s"] = release
        rows[-1]["total_s"] += release
        write_csv(file, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--workers", type=int, default=1, help="Parallel bzip2 decoding only")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(CHECKED),
        default=["CPU-Checked"],
    )
    parser.add_argument("--maxiter", type=int, default=50)
    parser.add_argument("--loads", type=int, default=1, help="Sequential loads sharing one setup")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--shift", type=float, default=0.0)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--pause", type=float, default=0.0)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--download", action="store_true")
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--trace", action="store_true", help="One diagnostic solve, no warmup")
    actions.add_argument("--analyze", type=int, metavar="THREADS", help="Only PARDISO phase 11")
    actions.add_argument("--direct", type=int, metavar="THREADS", help="One PARDISO_64 solve")
    parser.add_argument(
        "--budget-kb", type=int, help="Required internal estimate limit for --direct"
    )
    args = parser.parse_args()
    if args.case != "guenda11m" and any(m.endswith("-Nodal") for m in args.methods):
        parser.error("Nodal block Jacobi is for the xyz displacement matrix only")
    if min(args.workers, args.maxiter, args.repeat) < 1 or not 0 < args.rtol < 1:
        parser.error("Expected positive counts and 0 < rtol < 1")
    if args.interval < 1 or not 0 <= args.pause < np.inf or (args.pause and not args.trace):
        parser.error("Use a positive interval and a nonnegative pause in trace mode")
    if args.loads < 1 or (args.loads != 1 and not (args.trace or args.direct)):
        parser.error("--loads requires --trace or --direct and a positive count")
    if args.trace and (len(args.methods) != 1 or args.repeat != 1):
        parser.error("Trace one solver and one run at a time")
    if args.analyze is not None and (args.analyze < 1 or args.shift):
        parser.error("Use a positive thread count and the original matrix for analysis")
    if args.direct is not None:
        if args.direct < 1 or not args.budget_kb or args.budget_kb < 1 or args.repeat != 1:
            parser.error("Use positive threads and --budget-kb for one direct run")
    elif args.budget_kb is not None:
        parser.error("--budget-kb is for --direct")
    if args.download:
        name, _, digest = CASES[args.case]
        verified_input(name, URL + name, digest, download=True)
        print("SHA-256 OK", name)
        return
    a = matrix(args.case, workers=args.workers)
    print(f"{args.case}: n={a.shape[0]}, nnz={a.nnz}")
    if args.prepare:
        return
    with record("m3e", vars(args)) as output:
        if args.analyze is not None:
            start = perf_counter()
            estimate = pardiso_memory(a, args.analyze)
            row = dict(
                case=args.case,
                n=a.shape[0],
                nnz=a.nnz,
                threads=args.analyze,
                elapsed_s=perf_counter() - start,
                **asdict(estimate),
                peak_kb=estimate.peak_kb,
            )
            print(row)
            write_csv(output / "symbolic.csv", [row])
            return
        system = manufactured(args.case, a, args.shift)
        if args.direct or args.trace:
            diagnose(system, args, output)
            return
        rows = []
        for row in bench(system, args.methods, args.repeat, args.maxiter, args.rtol):
            rows.append(row)
            write_csv(output / "static.csv", rows)


if __name__ == "__main__":
    main()
