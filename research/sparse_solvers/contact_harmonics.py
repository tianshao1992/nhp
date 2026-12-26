"""Two-axis chain. Compare cold and reused sparse solves against full Newton HB."""

import argparse
from math import tau
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, NewtonSolver
from nhp.fem import ContactHarmonics, FEMatrices
from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare, state_durations
from nhp.timing import Timings
from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record


def chain(nodes):
    """Synthetic 2D chain. 两端相对位移为切向、法向接触坐标，首节点受力。"""
    if nodes < 2:
        raise ValueError("Need at least two nodes")
    diff = diags([-1.0, 1.0], [0, 1], shape=(nodes - 1, nodes))
    k = kron(eye(nodes), [[6.0, 0.4], [0.4, 9.0]]) + kron(diff.T @ diff, np.diag([1.2, 1.6]))
    m = eye(2 * nodes)
    fe = FEMatrices(M=m, K=k, C=0.05 * m + 0.02 * k)
    start = csr_matrix(([1.0, 1.0], ([0, 1], [0, 1])), shape=(2 * nodes, 2))
    return fe, start - start[::-1, ::-1], start


def full_reference(fe, loads, config):
    """可逆坐标变换 x=Tq，使 q[:2]=Vᵀx。All physical DOFs remain in Newton."""
    n = fe.K.shape[0]
    t = np.eye(n)
    t[:2, -2:] = np.eye(2)
    model = fe.project(t).to_model()
    directions = t.T @ loads.toarray()

    def solve(omega, b, law):
        harmonic = directions @ b[1]
        load = HarmonicLoad(np.arange(n), cosine=harmonic.real, sine=-harmonic.imag)
        hb = HarmonicBalance(model, load, law, config)
        q = NewtonSolver(hb, max_err=1e-11).solve_w_X(omega).numpy().reshape(-1, 2, n)
        return (q[:, 0] - 1j * q[:, 1]) @ t.T

    return solve


def fractions(law, d, samples):
    pairs = np.stack((d.real, -d.imag), axis=1)
    intervals = state_durations(prepare(law, pairs, samples))
    opened = sum(dt for mode, dt, _ in intervals if mode == "open")
    sliding = sum(dt for mode, dt, _ in intervals if mode in ("positive", "negative"))
    return opened / tau, sliding / tau


def phase_times(timings):
    """Top-level times are disjoint. 子项已计入上层，不能重复相加。"""
    if timings is None:
        return {}
    summary = timings.summary()
    fields = {}
    for key in (
        "contact.responses",
        "contact.project",
        "contact.interface",
        "contact.recover",
        "contact.recheck",
        "contact.balance",
        "contact.factor",
        "port.force",
        "port.hit",
        "port.tangent",
        "aft.project_force",
        "aft.reuse_force",
    ):
        count, seconds, _ = summary.get(key, (0, 0.0, 0.0))
        name = key.split(".")[1]
        fields[name + "_ms"] = seconds * 1000
        if not key.startswith("contact.") or key == "contact.factor":
            fields[name + "_calls"] = count
    return fields


def study(
    *,
    nodes=4,
    harmonics=3,
    frequencies=(0.7, 1.4, 2.1),
    amplitudes=(0.5, 1.0),
    preloads=(-1.0, 0.15, 3.0),
    backend="analytic",
    cache_mib=256,
    skip_full=False,
    repeat=1,
    compare_states=False,
    profile=False,
):
    """Rotate the order of independent linear-response and LM-state reuse options."""
    if harmonics < 1 or repeat < 1:
        raise ValueError("harmonics and repeat must be positive")
    if not skip_full and 4 * nodes * (harmonics + 1) > 1024:
        raise ValueError("Dense Newton reference exceeds 1024 slots. Use --skip-full")
    fe, ports, loads = chain(nodes)
    cfg = HBConfig(harmonics, max(128, 4 * harmonics), backend)
    reference = None if skip_full else full_reference(fe, loads, cfg)
    solver = ContactHarmonics(fe, ports, loads, cache_bytes=cache_mib * 1024**2)
    paths = [(True, False), (False, False)]
    if compare_states:
        paths += [(True, True), (False, True)]
    for trial in range(repeat + 1):
        # Trial zero warms both paths. Store only small port outputs for comparison.
        first = {}
        # Run identical parameter grids with and without the cache.
        i = trial % len(paths)
        for reuse, reuse_state in paths[i:] + paths[:i]:
            solver.clear()
            for w in frequencies:
                for amp in amplitudes:
                    b = np.zeros((harmonics + 1, 2), complex)
                    b[1] = [amp, -1j * amp]
                    for n0 in preloads:
                        law = Friction((0, 1), 2.0, 4.0, n0, 0.3, integration="event")
                        if not reuse:
                            solver.clear()
                        timings = Timings() if profile else None
                        start = perf_counter()
                        result = solver.solve(
                            w, b, law, cfg, reuse_state=reuse_state, timing_hook=timings
                        )
                        ms = 1000 * (perf_counter() - start)
                        key = (w, amp, n0)
                        ports_out = np.stack((result.displacement, result.reaction))
                        match = None
                        if key in first:
                            prev = first[key]
                            match = np.linalg.norm(ports_out - prev) / max(
                                1.0, np.linalg.norm(prev)
                            )
                            if not match <= 1e-10:
                                raise ArithmeticError(f"Cached port disagreement: {match:.2e}")
                        else:
                            first[key] = ports_out
                        opened, sliding = fractions(law, result.displacement, cfg.samples)
                        error = None
                        if reference is not None:
                            expected = reference(w, b, law)
                            scale = np.linalg.norm(expected) or 1.0
                            error = np.linalg.norm(result.x - expected) / scale
                            if not error < 1e-8:
                                raise ArithmeticError(f"Newton disagreement: {error:.2e}")
                        yield dict(
                            trial=trial,
                            reuse=reuse,
                            reuse_state=reuse_state,
                            dofs=2 * nodes,
                            harmonics=harmonics,
                            omega=w,
                            amplitude=amp,
                            preload=n0,
                            factorizations=result.factorizations,
                            cached_bytes=solver.cached_bytes,
                            total_ms=ms,
                            residual=result.residual,
                            mismatch=result.mismatch,
                            full_error=error,
                            port_difference=match,
                            passed=bool(result.residual <= 1e-8 and result.mismatch <= 1e-8),
                            open_fraction=opened,
                            sliding_fraction=sliding,
                            **phase_times(timings),
                        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--harmonics", type=int, default=3)
    parser.add_argument("--frequencies", type=float, nargs="+", default=[0.7, 1.4, 2.1])
    parser.add_argument("--amplitudes", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--preloads", type=float, nargs="+", default=[-1.0, 0.15, 3.0])
    parser.add_argument("--backend", choices=["ad", "analytic"], default="analytic")
    parser.add_argument("--cache-mib", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--compare-states",
        action="store_true",
        help="Pair both LM state settings with cold and cached linear solves",
    )
    parser.add_argument("--profile", action="store_true", help="Include per-stage times and counts")
    parser.add_argument("--skip-full", action="store_true", help="Omit the dense Newton reference")
    args = parser.parse_args()
    with record("contact-harmonics", vars(args)) as folder:
        rows = []
        for row in study(**vars(args)):
            rows.append(row)
            print(row, flush=True)
            write_csv(folder / "contact.csv", rows)


if __name__ == "__main__":
    main()
