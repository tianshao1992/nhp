"""Does a small coefficient change resolve a short slip? Compare against shooting."""

import argparse
from math import pi, tau
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_legendre

from nhp import HBConfig
from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_order import _timing
from nhp.fem import ContactHarmonics
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import OMEGA, trace
from research.sparse_solvers.contact_duration import CASE, crossings, follow
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_shooting import SIZE
from research.sparse_solvers.run import record


def spectrum(cycle, u, ports, order):
    """Project only the first seed from the validated affine time segments."""
    h = np.arange(order + 1)
    d = np.zeros((order + 1, 2), complex)
    edges = np.r_[cycle.start, u[cycle.n :], cycle.start + tau]
    for i, mode in enumerate(cycle.modes):
        left, right = edges[i : i + 2]
        x = u[SIZE * i : SIZE * (i + 1)]
        z = np.r_[x, np.cos(left), np.sin(left), 1.0, 0.0]
        # Per-interval Gauss integration resolves even a very brief sliding panel.
        half = (right - left) / 2
        xi, weights = roots_legendre(24 + int(1.6 * order * half))
        t = half * (xi + 1)
        a = cycle.matrices[mode]
        path = np.array([(expm(a * dt) @ z)[:8] for dt in t])
        d += (
            half
            / pi
            * (np.exp(-1j * np.outer(h, left + t)) @ ((ports.T @ path.T).T * weights[:, None]))
        )
    d[0] *= 0.5
    return d


def _events(cycle, u):
    # The cut lies inside a gap. The last transition starts the wrap-around gap.
    return tuple(zip(cycle.modes[1:], u[cycle.n :], strict=True))


def study(orders, targets, *, confirmations=2):
    """Retain an independent event sequence and use zero padding after the first HB solve."""
    policy = AdaptiveContact(orders, confirmations=confirmations)
    config = HBConfig(orders[0], max(128, 4 * orders[-1]), "analytic")
    _, (five, _) = trace(CASE)
    widths = (
        np.array([43, 38, 33, 28, 24, 22, 20, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 6, 4, 2, 1])
        / 1000
    )
    path = list(follow(five, widths))
    if not path[-1][0]["passed"]:
        raise ArithmeticError("Incomplete shooting path")
    fe, v, loads = chain(4)
    solver = ContactHarmonics(fe, v, loads)
    for k in targets:
        pair = list(crossings(path, k))
        if len(pair) != 2 or not all(r["passed"] for r, _, _ in pair):
            raise ArithmeticError(f"Two verified shooting seeds required at {k}")
        schedules = [_events(c, x) for _, c, x in pair]
        for index, (ref, cycle, u) in enumerate(pair):
            seed = spectrum(cycle, u, v, orders[0])
            start = perf_counter()
            run = policy.solve(
                solver,
                OMEGA,
                [[0, 0], [1, -1j]],
                CASE.law(k),
                config,
                initial=seed,
                reuse_state=True,
                polish=True,
                port_atol=2e-10,
                expected_modes=cycle.modes,
            )
            elapsed = perf_counter() - start
            for step in run.history:
                events = tuple(zip(step.modes, step.starts, strict=True))
                phase, duration = _timing(schedules[index], events)
                other, _ = _timing(schedules[1 - index], events)
                # External audit only. Never use the reference times to stop refinement.
                verified = (
                    phase < other
                    and phase <= policy.phase_atol
                    and duration <= policy.duration_rtol
                )
                cc = step.cycle
                yield dict(
                    k=k,
                    ref_radius=ref["radius"],
                    ref_slip=ref["slip"],
                    ref_phase=phase,
                    ref_duration=duration,
                    other_phase=other,
                    nearer=phase < other,
                    verified=verified,
                    solve_seconds=elapsed if step is run.history[-1] else None,
                    field_residual=run.solution.field_residual if step is run.history[-1] else None,
                    order=step.order,
                    modes=" ".join(step.modes),
                    phase=step.phase,
                    duration=step.duration,
                    coefficients=step.coefficients,
                    dynamic=step.dynamic,
                    peak=step.peak,
                    loss=step.loss,
                    slip=cc.sliding_fraction,
                    slip_error=cc.sliding_fraction / ref["slip"] - 1,
                    reason=step.reason,
                    matches=step.matches,
                    accepted=step.matches >= policy.confirmations,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs="+", default=[95, 127, 159, 191, 223, 255])
    parser.add_argument("--targets", type=float, nargs="+", default=[562.6, 562.645])
    parser.add_argument("--confirmations", type=int, default=2)
    args = parser.parse_args()
    with record("contact-refinement", vars(args)) as folder:
        rows = []
        for row in study(**vars(args)):
            rows.append(row)
            write_csv(folder / "orders.csv", rows)
            print(
                f"k={row['k']}  H{row['order']}  {row['reason']}  slip error {row['slip_error']:.3%}  accepted={row['accepted']}  verified={row['verified']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
