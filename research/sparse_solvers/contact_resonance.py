"""谐波共振漏检 / A short, reproducible test of premature order selection."""

import argparse
from math import pi, tau

import numpy as np
from scipy.linalg import expm
from scipy.optimize import root

from nhp import HBConfig
from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_order import _timing
from nhp.fem import ContactHarmonics, FEMatrices
from nhp.forces import Friction
from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record


def problem(frequency=7.0, damping=1e-4):
    """Use an order-one normal response even when the natural frequency changes."""
    if not 1 < frequency < np.inf or not 0 < damping < np.inf:
        raise ValueError("Choose a normal frequency above the drive and positive damping")
    eye = np.eye(2)
    fe = FEMatrices(M=eye, K=np.diag([2.0, frequency**2]), C=np.diag([0.1, damping]))
    force = Friction((0, 1), 2e-4, 1e-2, -5e-3, 0.3, integration="event")
    load = np.array([[0, 0], [-5j, frequency**2 - 1]])
    return ContactHarmonics(fe, eye, eye), load, force


def reference(frequency=7.0, damping=1e-4, *, panels=2048):
    """Independent affine time solution. One positive slip between entry and exit.

    z=(x,y,vx,vy,sin θ,cos θ,1,T). Start inside the gap at π and finish at 3π.
    一次重接、粘着、正滑、再分离。事件次序和可行性另行验算。
    """
    if not 1 < frequency < np.inf or not 0 < damping < np.inf or panels < 32:
        raise ValueError("Require a frequency above the drive, positive damping and >=32 panels")
    a = np.zeros((8, 8))
    a[:2, 2:4] = np.eye(2)
    a[2, [0, 2, 4]] = [-2.0, -0.1, 5.0]
    a[3, [1, 3, 5]] = [-(frequency**2), -damping, frequency**2 - 1]
    a[4, 5], a[5, 4] = 1.0, -1.0
    normal = np.array([0, 0.01, 0, 0, 0, 0, -0.005, 0])
    stick = a.copy()
    stick[3] -= normal
    slide = stick.copy()
    stick[2, -1], stick[-1, 2] = -1.0, 2e-4
    slide[2] -= 0.3 * normal
    systems = (a, stick, slide, a)

    def match(y, check=False):
        state = np.r_[y[:4], 0.0, -1.0, 1.0, 0.0]
        edges = np.r_[pi, y[4:], 3 * pi]
        conditions = []
        for i, matrix in enumerate(systems):
            width = edges[i + 1] - edges[i]
            if check:
                if width <= 0:
                    raise ArithmeticError("Nonpositive segment in affine reference")
                z = state
                transfer = expm(matrix * (width / panels))
                for _ in range(panels - 1):
                    z = transfer @ z
                    n = normal @ z
                    if i in (0, 3):
                        valid = n < 0
                    elif i == 1:
                        valid = 0.3 * n > abs(z[-1])
                    else:
                        valid = n > 0 and 2e-4 * z[2] > 0.003 * z[3]
                    if not valid:
                        raise ArithmeticError("Invalid open, stick or positive sliding interval")
            state = expm(matrix * width) @ state
            if i == 1:
                conditions.append((state[-1] - 0.3 * (normal @ state)) / 2e-4)
            elif i != 3:
                conditions.append((normal @ state) / 0.01)
        return np.r_[state[:4] - y[:4], conditions]

    # No HB state is supplied. Use the linear response at π only.
    d = -np.array([-5j, frequency**2 - 1]) / np.array([1 + 0.1j, frequency**2 - 1 + 1j * damping])
    guess = np.r_[d.real, -d.imag, 5 * pi / 3, tau + 0.4, 7 * pi / 3]
    y = root(match, guess, tol=1e-12).x
    if not np.max(abs(match(y))) < 1e-10:
        # Near resonance the seven-variable solve can stall. For fixed switches,
        # 先解 (I - A) u₀ = b 消去初态，再求三个事件，最后回原方程精化。
        def periodic(edges):
            cycle = np.eye(8)
            widths = np.diff(np.r_[pi, edges, 3 * pi])
            for matrix, width in zip(systems, widths, strict=True):
                cycle = expm(matrix * width) @ cycle
            load = cycle[:4, 4:] @ [0.0, -1.0, 1.0, 0.0]
            state = np.linalg.solve(np.eye(4) - cycle[:4, :4], load)
            return np.r_[state, edges]

        edges = root(lambda t: match(periodic(t))[4:], guess[4:], tol=1e-12).x
        y = root(match, periodic(edges), tol=1e-12).x
    if not np.max(abs(match(y, check=True))) < 1e-10:
        raise ArithmeticError("Affine reference did not close")
    return tuple(zip(("elastic", "positive", "open"), y[4:], strict=True))


def compare(frequency, damping, probes):
    solver, b, law = problem(frequency, damping)
    orders = tuple(range(1, 32, 2))
    config = HBConfig(1, max(128, 4 * (orders[-1] + max(probes))), "analytic")
    results = []
    for extra in probes:
        policy = AdaptiveContact(orders, probe=extra)
        run = policy.solve(
            solver,
            1.0,
            b,
            law,
            config,
            reuse_state=True,
        )
        results.append((policy, run))
    events = reference(frequency, damping)
    for policy, run in results:
        last = run.history[-1]
        phase, duration = _timing(events, tuple(zip(last.modes, last.starts, strict=True)))
        yield dict(
            frequency=frequency,
            damping=damping,
            probe=policy.probe,
            order=last.order,
            solves=len(run.history),
            probes=sum(s.probe is not None for s in run.history),
            field=run.solution.field_residual,
            phase=phase,
            duration=duration,
            converged=run.converged,
            passed=run.converged
            and phase <= policy.phase_atol
            and duration <= policy.duration_rtol,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency", nargs="+", type=float, default=[7, 9, 11, 13, 15, 17])
    parser.add_argument("--damping", nargs="+", type=float, default=[1e-4])
    parser.add_argument("--probe", nargs="+", type=int, default=[0, 2, 8, 16])
    args = parser.parse_args()
    with record("contact-resonance", vars(args)) as folder:
        rows = []
        for w in args.frequency:
            for c in args.damping:
                rows.extend(compare(w, c, args.probe))
                write_csv(folder / "comparison.csv", rows)
        for extra in args.probe:
            group = [r for r in rows if r["probe"] == extra]
            print(f"probe={extra}: {sum(r['passed'] for r in group)}/{len(group)} schedules passed")


if __name__ == "__main__":
    main()
