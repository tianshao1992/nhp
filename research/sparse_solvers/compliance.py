"""同位自柔度预警 / Find weak-mode errors after both PCG residuals pass."""

import argparse
from time import perf_counter

import numpy as np
from numpy.linalg import norm
from scipy.sparse import eye
from scipy.sparse.linalg import splu

from nhp.fem import PCG, accurate_residual, compliance_bounds, rigid_body_modes
from nhp.tools.Results import write_csv
from research.sparse_solvers.enclosure import certified_compliance, within_interval_goal
from research.sparse_solvers.run import record
from research.sparse_solvers.verification import solid

METHODS = {
    "Jacobi": ("jacobi", 0),
    "Elastic3": ("elastic", 3),
    "Elastic6": ("elastic", 6),
    "Block6": ("elastic-block", 6),
}


def specimen(nx, width, spring, amplitude, poisson=0.3):
    """K + σI on the free mesh, or a clamped beam for σ = 0."""
    if (
        min(nx, width) < 1
        or not 0 <= spring < np.inf
        or not 0 <= amplitude < np.inf
        or not -1 < poisson < 0.5
    ):
        raise ValueError("Check geometry, spring, amplitude and Poisson ratio")
    fe, nodes = solid(nx, width, poisson)
    modes = rigid_body_modes(nodes)
    if not spring:
        free = nodes[:, 0] > 0
        nodes = nodes[free]
        dofs = np.repeat(free, 3)
        fe = fe.restrict(np.flatnonzero(dofs))
        modes = modes[dofs]
    # Use exactly the same symmetric operator for checks, reference and PCG.
    k = (fe.K + fe.K.T) * 0.5
    a = k + spring * eye(k.shape[0], format="csr") if spring else k
    if spring and np.any(a.diagonal() <= k.diagonal()):
        raise ArithmeticError("Spring stiffness lost in the stored diagonal")
    hard = k @ np.random.default_rng(77).standard_normal(k.shape[0])
    hard /= norm(hard)
    if spring:
        soft = {"translation": modes[:, 0], "rotation": modes[:, 5]}
        physical = modes
    else:
        # Euler–Bernoulli trial shape for transverse tip bending, including rotation.
        t = nodes[:, 0] / nx
        y = nodes[:, 1] - width / 2
        bend = np.column_stack(
            (-1.5 * y * t * (2 - t) / nx, 0.5 * t**2 * (3 - t), np.zeros_like(t))
        ).ravel()
        # Independent out-of-plane load tests what the in-plane probe misses.
        tip = np.zeros_like(bend)
        tip[2::3] = nodes[:, 0] == nx
        soft = {"bending": bend, "tip_z": tip}
        physical = np.column_stack((modes, bend))
    loads = {name: hard + amplitude * v / norm(v) for name, v in soft.items()}
    return a, modes, physical, loads if amplitude else {"control": hard}


def references(a, loads, floor=None):
    """SuperLU with two defect corrections. 独立记录参照解末次变化及平衡。"""
    lu = splu(a.tocsc())
    values, solutions = {}, []
    for name, f in loads.items():
        u = lu.solve(f)
        for _ in range(2):
            previous = f @ u
            u += lu.solve(accurate_residual(a, u, f))
        h = f @ u
        if not np.isfinite(h) or h <= 0:
            raise ArithmeticError("Expected positive reference compliance")
        values[name] = dict(
            reference=h,
            ref_change=abs(previous / h - 1),
            ref_residual=norm(accurate_residual(a, u, f)) / norm(f),
        )
        if floor is not None:
            solutions.append(u)
    if floor is not None:
        f = np.column_stack(list(loads.values()))
        intervals = certified_compliance(a, f, np.column_stack(solutions), floor)
        for ref, (lo, hi) in zip(values.values(), intervals, strict=True):
            ref.update(ref_lower=lo, ref_upper=hi)
    return values


def probe(solver, f, x, modes, physical, extra):
    """Each check acts on the same solution. 复核费用包含主机补偿残差。"""

    def cycle(r):
        z = solver.apply(solver.xp.asarray(r))
        return z if solver.xp is np else z.get()

    info = dict(extra_steps=0, extra_converged=None)

    def enriched(r):
        # The inner solve supplies a direction only. It need not have converged.
        delta = solver.solve(r[:, 0], rtol=1e-8, maxiter=extra)
        info.update(extra_steps=delta.steps, extra_converged=delta.converged)
        return np.column_stack((physical, delta.x))

    checks = {"Cycle": cycle, "Rigid3": modes[:, :3], "Rigid6": modes}
    if physical.shape[1] > 6:
        checks["Bend"] = physical[:, -1]
    checks["Combined"] = lambda r: np.column_stack((physical, cycle(r)))
    if extra:
        checks["Enriched"] = enriched
    for label, directions in checks.items():
        start = perf_counter()
        check = compliance_bounds(solver.host, f, x, directions=directions)
        yield label, check, 1000 * (perf_counter() - start), info.copy()


def measure(solver, f, ref, modes, physical, *, rtol, goal, maxiter=1500, extra=0):
    start = perf_counter()
    out = solver.solve(f, rtol=rtol, maxiter=maxiter)
    solve_ms = 1000 * (perf_counter() - start)
    x, w = out.x, solver.scale
    start = perf_counter()
    r = accurate_residual(solver.host, x, f)
    raw = max(out.residual, norm(r) / norm(f))
    scaled = max(out.scaled_residual, norm(w * r) / norm(w * f))
    balanced = out.converged and max(raw, scaled) <= rtol
    h0 = f @ x + x @ r
    linear = abs(x @ r / h0) if h0 > 0 else np.inf
    linear_ms = 1000 * (perf_counter() - start)
    truth = ref["reference"]
    ref_ok = ref["ref_residual"] <= 1e-9 and ref["ref_change"] <= goal / 100
    if "ref_lower" in ref:
        lo, hi = ref["ref_lower"], ref["ref_upper"]
        ref_ok = ref_ok and within_interval_goal(truth, lo, hi, goal / 100)
    for name, check, ms, info in probe(solver, f, x, modes, physical, extra):
        lower = check.lower.item()
        signal = check.gain.item() / lower if check.stationary.item() > 0 and lower > 0 else None
        error = abs(check.stationary.item() / truth - 1)
        corrected = abs(lower / truth - 1)
        output_ok = corrected <= goal
        if "ref_lower" in ref:
            output_ok = within_interval_goal(lower, lo, hi, goal)
        yield dict(
            **ref,
            ref_ok=ref_ok,
            solve_ms=solve_ms,
            steps=out.steps,
            residual=raw,
            scaled=scaled,
            balanced=balanced,
            raw_error=abs(f @ x / truth - 1),
            linear=linear,
            linear_ms=linear_ms,
            error=error,
            probe=name,
            rank=check.rank,
            probe_ms=ms,
            **info,
            signal=signal,
            corrected=corrected,
            passed=ref_ok and balanced and output_ok,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nx", type=int, default=12)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--spring", type=float, default=1e-10)
    parser.add_argument("--amplitude", type=float, default=1e-7)
    parser.add_argument("--rtol", type=float, nargs="+", default=[1e-6])
    parser.add_argument("--goal", type=float, default=1e-6)
    parser.add_argument("--maxiter", type=int, default=1500)
    parser.add_argument("--extra", type=int, default=4)
    parser.add_argument("--floor", type=float, help="Prove a spectral floor on at most 512 DOFs")
    parser.add_argument("--balance", action="store_true", help="Use physical modes in PCG.coarse")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if (
        min(args.maxiter, args.repeat) < 1
        or args.extra < 0
        or not all(0 < tol < 1 for tol in [args.goal, *args.rtol])
    ):
        parser.error("Check iteration budgets and tolerances")
    if args.floor is not None:
        n = 3 * (args.nx + bool(args.spring)) * (args.width + 1) ** 2
        if n > 512 or not 0 < args.floor < np.inf:
            parser.error("Use a positive floor with at most 512 unknowns")
    with record("compliance", vars(args)) as folder:
        a, modes, physical, loads = specimen(
            args.nx, args.width, args.spring, args.amplitude, args.poisson
        )
        refs = references(a, loads, args.floor)
        rows = []
        for trial in range(args.repeat + 1):
            i = trial % len(args.methods)
            for name in args.methods[i:] + args.methods[:i]:
                method, count = METHODS[name]
                start = perf_counter()
                solver = PCG(
                    a,
                    cuda=args.device == "cuda",
                    preconditioner=method,
                    candidates=modes[:, :count] if count else None,
                    coarse=physical if args.balance else None,
                )
                setup_ms = 1000 * (perf_counter() - start)
                for case, f in loads.items():
                    for tol in args.rtol:
                        for row in measure(
                            solver,
                            f,
                            refs[case],
                            modes,
                            physical,
                            rtol=tol,
                            goal=args.goal,
                            maxiter=args.maxiter,
                            extra=args.extra,
                        ):
                            rows.append(
                                dict(
                                    n=len(f),
                                    trial=trial,
                                    method=name,
                                    load=case,
                                    rtol=tol,
                                    setup_ms=setup_ms,
                                    **row,
                                )
                            )
                            print(
                                f"{trial} {name:8} {case:11} {tol:g} {row['probe']:9} "
                                f"{row['error']:.3e} -> {row['corrected']:.3e} "
                                f"{'OK' if row['passed'] else 'MISS'}",
                                flush=True,
                            )
                        write_csv(folder / "compliance.csv", rows)


if __name__ == "__main__":
    main()
