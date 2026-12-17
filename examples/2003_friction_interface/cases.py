"""Petrov & Ewins (2003), Eqs. (35)–(36) / 构造模型并追踪频响。"""

from concurrent.futures import ProcessPoolExecutor
from math import pi
from pathlib import Path

import numpy as np

from nhp import (
    FrequencySweep,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    NewtonSolver,
    SolverError,
)
from nhp.forces import Friction, Gap

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONFIG = HBConfig(harmonics=10, samples=512, derivatives="analytic")
SYSTEM = Model(K=40, C=0.4, M=1)
GAPS = (-10, -5, 0, 5, 10)
STIFFNESS = {
    5: (0, 120, 240, 2400, 2400000),
    0: (0, 120, 240, 2400, 2400000),
    -5: (0, 60, 120, 240),
}
PRELOADS = (-100, 0, 100, 300, 600, 900, 2000)
MODULATIONS = (0, 200, 400, 800, 3200)


def normal(g, k, balanced=True):
    """Fig. 2–3. Subtract the initial compressive force by a constant load."""
    dc = max(0, -g * k) if balanced else 0
    fl = HarmonicLoad((0,), sine=100, dc=dc)
    fn = Gap((0,), g=g, k=k, integration="event")
    return HarmonicBalance(SYSTEM, fl, fn, CONFIG)


def prescribed(n0, a, phase):
    """Fig. 4–7. N(θ) = [N₀ + a sin(θ+φ)]₊."""
    fl = HarmonicLoad((0,), sine=100)
    fn = Friction((0,), kx=30, ky=0, n0=n0, mu=0.3, a0=a, phase=phase, integration="event")
    return HarmonicBalance(SYSTEM, fl, fn, CONFIG)


def coupled(balanced):
    """Fig. 8. The nhp normal reaction is N−N₀. Use −N₀ on the right for Eq. (36)."""
    model = Model(K=[[40, 0], [0, 80]], C=[[0.4, 0], [0, 0.4]], M=[[1, 0], [0, 1]])
    fl = HarmonicLoad((0, 1), sine=100, dc=(0, 0 if balanced else -300))
    fn = Friction((0, 1), kx=30, ky=40, n0=300, mu=0.3, integration="event")
    return HarmonicBalance(model, fl, fn, CONFIG)


def cases():
    """Case identifiers exclude figure numbers so repeated curves need just one solve."""
    for balanced in (True, False):
        yield f"xy_{'balanced' if balanced else 'printed'}", coupled(balanced), 25
    for g in GAPS:
        for k in STIFFNESS.get(g, (120,)):
            yield f"g{g}_k{k}", normal(g, k), 20
            if g < 0 and k:
                yield f"g{g}_k{k}_printed", normal(g, k, False), 20
    pairs = [(n, 200) for n in PRELOADS] + [(300, a) for a in MODULATIONS if a != 200]
    for n, a in pairs:
        for phase, tag in [(0, "sin"), (pi / 2, "cos")]:
            yield f"n{n}_a{a}_{tag}", prescribed(n, a, phase), 12


def zero_gap_seed(omega, stiffness):
    """固定频率逐级增刚 / Warm-start the high-frequency, zero-gap branch."""
    q = None
    for k in np.geomspace(5, stiffness, 40):
        solver = NewtonSolver(normal(0, k), max_iter=80, max_err=1e-9)
        q = solver.solve_w_X(omega, X0=q)
    return q


def scan(problem, limit):
    """Follow the folded branch and retain diagnostics in continuation order."""
    # 正间隙在高频全分离。零间隙的刚性极限改用刚度延拓找到高频起点。
    initial = None
    gap = problem.fn if isinstance(problem.fn, Gap) else None
    if gap is not None and gap.g == 0 and gap.k == max(STIFFNESS[0]):
        initial = zero_gap_seed(limit, gap.k)
    descending = initial is not None or (gap is not None and gap.g > 0)
    start, stop = (limit, 0.75) if descending else (0.75, limit)
    sweep = FrequencySweep(
        start=start,
        stop=stop,
        arc_len=0.055,
        weight=1 / 5,
        weight_w=1 / 6,
        endpoints=True,
        min_step=2e-12,
        max_iter=32,
        max_step=40,
        max_err=1e-9,
        newton_options=dict(max_iter=80, max_err=1e-9),
    )
    rows = []
    for w, q, info in sweep.steps(problem, initial=initial):
        rows.append([w.item(), info.residual_norm, info.iterations, *q.flatten().tolist()])
    return np.array(rows)


def compute(name):
    _, problem, limit = next(c for c in cases() if c[0] == name)
    branch = scan(problem, limit)
    np.savez_compressed(RESULTS / f"{name}.npz", branch=branch)
    print(f"{name:22s} {len(branch):4d} points  max |R|={branch[:, 1].max():.2e}", flush=True)


def solve_all(jobs):
    RESULTS.mkdir(exist_ok=True, parents=True)
    names = [c[0] for c in cases()]
    if jobs == 1:
        for name in names:
            compute(name)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(compute, names))


def fixed_frequency(problem):
    """Fig. 7. An unsuccessful Newton iterate must never seed the next point."""
    solver = NewtonSolver(problem, max_iter=80, max_err=1e-10)
    q = None
    for w in np.linspace(0.75, 12, 226):
        try:
            q = solver.solve_w_X(w, X0=q)
        except SolverError:
            pass
        info = solver.last_info
        yield w, info.converged, info.iterations, info.residual_norm, info.message
