"""阶次加密与事件力 / Resolve a contact orbit at increasing Fourier orders."""

import argparse
from dataclasses import asdict
from math import pi

import numpy as np

from nhp import HBConfig
from nhp.analysis import contact_cycle, harmonic_work
from nhp.fem import ContactHarmonics
from nhp.forces import Friction
from nhp.local import SolverError
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.run import record


def _pad(d, size):
    return np.pad(d, ((0, size - len(d)), (0, 0)))


def _distance(d, ref):
    """Relative RMS of the two local displacements, including the DC term."""

    def rms(x):
        return np.sqrt(abs(x[0]) @ abs(x[0]) + 0.5 * np.vdot(x[1:], x[1:]).real)

    return rms(_pad(d, len(ref)) - ref) / (rms(ref) or 1.0)


def _work(fe, loads, omega, amplitude, out, cycle, *, split=None, drive=1):
    """Check harmonic energy exchange. A period-doubled orbit is driven at h=2."""
    x = out.x
    supplied = pi * np.vdot(loads @ amplitude, 1j * drive * x[drive]).real
    rate = 1j * np.arange(len(x))[:, None] * x
    damping = pi * omega * np.einsum("hi,ih->h", rate.conj(), fe.C @ rate.T).real
    work = harmonic_work(out.displacement, out.reaction)
    balance = damping + work.sum(axis=1)
    balance[drive] -= supplied
    scale = abs(supplied) or 1.0
    metrics = dict(
        drive=supplied,
        damping=damping.sum(),
        work_defect=abs(supplied - damping.sum() - cycle.loss - cycle.normal_work) / scale,
        harmonic_defect=np.max(abs(balance)) / scale,
    )
    if split is not None:
        metrics.update(
            first_work=work[1, 0],
            retained_work=work[:split, 0].sum(),
            added_work=work[split:, 0].sum(),
            added_normal=work[split:, 1].sum(),
            added_damping=damping[split:].sum(),
        )
    return metrics


def study(
    *,
    nodes,
    orders,
    frequencies,
    preloads,
    backend="analytic",
    compare_starts=False,
    seed_order=None,
):
    """Hold frequency and law fixed while enriching. Keep failures and distinct roots visible."""
    if not orders or min(orders) < 1 or list(orders) != sorted(set(orders)):
        raise ValueError("Choose strictly increasing positive harmonic orders")
    if seed_order is not None and not 1 <= seed_order < min(orders):
        raise ValueError("Choose a seed order below every requested order")
    fe, ports, loads = chain(nodes)
    solver = ContactHarmonics(fe, ports, loads)
    for omega in frequencies:
        for preload in preloads:
            law = Friction((0, 1), 2.0, 4.0, preload, 0.3, integration="event")
            d = None
            rows = []
            for order in orders:
                cfg = HBConfig(order, max(128, 4 * order), backend)
                b = np.zeros((order + 1, 2), complex)
                b[1] = [1.0, -1j]
                initial = None if d is None or seed_order is not None else _pad(d, len(b))
                row = dict(
                    omega=omega,
                    preload=preload,
                    order=order,
                    initial_order=seed_order if initial is None else len(d) - 1,
                    equations_ok=False,
                    error=None,
                    start_difference=None,
                    cold_ok=None,
                    cold_error=None,
                )
                rows.append(row)
                try:
                    out = solver.solve(
                        omega, b, law, cfg, initial=initial, seed_order=seed_order, reuse_state=True
                    )
                except (ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
                    row["error"] = str(exc)
                else:
                    cycle = contact_cycle(law, out.displacement)
                    energy = _work(fe, loads, omega, b[1], out, cycle)
                    checks = [
                        out.residual,
                        out.mismatch,
                        energy["work_defect"],
                        energy["harmonic_defect"],
                    ]
                    row.update(
                        port=out.displacement,
                        **asdict(cycle),
                        residual=out.residual,
                        mismatch=out.mismatch,
                        **energy,
                        equations_ok=bool(np.max(checks) <= 1e-8),
                    )
                    if row["equations_ok"]:
                        d = out.displacement
                    del out
                if compare_starts and row["initial_order"] is not None:
                    try:
                        cold = solver.solve(omega, b, law, cfg, reuse_state=True)
                        row["cold_ok"] = bool(max(cold.residual, cold.mismatch) <= 1e-8)
                        if row["equations_ok"] and row["cold_ok"]:
                            row["start_difference"] = _distance(cold.displacement, d)
                        del cold
                    except (ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
                        row["cold_ok"] = False
                        row["cold_error"] = str(exc)

            # Do not silently promote a lower order if the requested reference failed.
            ref = rows[-1]
            for row in rows:
                port = row.pop("port", None)
                if row["equations_ok"] and ref["equations_ok"]:
                    row["port_difference"] = _distance(port, d)
                    for field in (
                        "normal_peak",
                        "shear_peak",
                        "loss",
                        "open_fraction",
                        "sliding_fraction",
                    ):
                        row[field + "_delta"] = abs(row[field] - ref[field])
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--orders", type=int, nargs="+", default=[1, 3, 5, 9, 15, 23, 31])
    parser.add_argument("--frequencies", type=float, nargs="+", default=[0.7, 1.4, 2.1])
    parser.add_argument("--preloads", type=float, nargs="+", default=[-1.0, 0.15, 0.5, 3.0])
    parser.add_argument("--backend", choices=["analytic", "ad"], default="analytic")
    parser.add_argument("--compare-starts", action="store_true")
    parser.add_argument("--seed-order", type=int, help="Solve this order first for every target")
    args = parser.parse_args()
    with record("contact-order", vars(args)) as directory:
        rows = []
        for row in study(**vars(args)):
            rows.append(row)
            if row["order"] == args.orders[-1]:
                # Failed solves may not have response metrics. Preserve their error fields.
                fields = dict.fromkeys(k for r in rows for k in r)
                write_csv(directory / "orders.csv", [fields | r for r in rows])
                print(
                    f"ω={row['omega']} preload={row['preload']} H={row['order']} "
                    f"reference={'OK' if row['equations_ok'] else 'MISS'}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
