"""预测遗漏谐波 / Compare two port predictions with actual same-frequency refinements."""

import argparse
from time import perf_counter

import numpy as np

from nhp import HBConfig
from nhp.analysis import contact_cycle
from nhp.fem import ContactHarmonics
from nhp.forces import Friction
from nhp.local import SolverError
from nhp.timing import Timings
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_order import _distance, _pad, _work
from research.sparse_solvers.run import record

_FAILURES = (ArithmeticError, SolverError, np.linalg.LinAlgError)


def _band(row, label, series, start):
    """Euclidean harmonic amplitudes, followed by the RMS over the new band."""
    amplitudes = np.linalg.norm(series[start:], axis=1)
    row[label + "_rms"] = np.linalg.norm(amplitudes) / np.sqrt(2)
    row[label + "_first"] = amplitudes[0]
    row[label + "_second"] = amplitudes[1] if len(amplitudes) > 1 else None
    row[label + "_dominant"] = start + np.argmax(amplitudes) if amplitudes.any() else None


def _observables(row, label, cycle):
    for name in ("loss", "normal_peak", "open_fraction", "sliding_fraction"):
        row[label + "_" + name] = getattr(cycle, name)


def _correct(row, label, solver, fe, loads, omega, b, law, cfg, initial):
    """Only corrected, reconstructed and work-checked states may serve as references."""
    timings = Timings()
    row[label + "_ok"] = False
    try:
        out = solver.solve(
            omega, b, law, cfg, initial=initial, reuse_state=True, timing_hook=timings
        )
        cycle = contact_cycle(law, out.displacement)
        energy = _work(fe, loads, omega, b[1], out, cycle, split=row["order"] + 1)
    except _FAILURES as exc:
        row[label + "_error"] = str(exc)
        return None
    stages = timings.summary()
    row[label + "_factors"] = out.factorizations
    row[label + "_interface_ms"] = 1e3 * stages["contact.interface"][1]
    row[label + "_tangents"] = stages.get("port.tangent", (0,))[0]
    row[label + "_residual"] = out.residual
    row[label + "_mismatch"] = out.mismatch
    row.update({label + "_" + name: value for name, value in energy.items()})
    _observables(row, label, cycle)
    checks = [out.residual, out.mismatch, energy["work_defect"], energy["harmonic_defect"]]
    if not np.max(checks) <= 1e-8:
        row[label + "_error"] = "Balance, port mismatch or cycle work exceeds tolerance"
        return None
    row[label + "_ok"] = True
    return out.displacement


def study(
    *, nodes, orders, frequencies, preloads, backend="analytic", compare_starts=False, refine=False
):
    """Probe each K independently from the same H. Last K is a finite reference."""
    if len(orders) < 2 or min(orders) < 1 or list(orders) != sorted(set(orders)):
        raise ValueError("Choose two or more strictly increasing positive orders")
    fe, ports, loads = chain(nodes)
    solver = ContactHarmonics(fe, ports, loads)
    start = orders[0] + 1
    samples = max(128, 4 * orders[-1])
    drive = np.zeros((orders[-1] + 1, 2), complex)
    drive[1] = [1.0, -1j]
    for omega in frequencies:
        for preload in preloads:
            law = Friction((0, 1), 2.0, 4.0, preload, 0.3, integration="event")
            base = dict(omega=omega, preload=preload, order=orders[0], reference=orders[-1])
            low = _correct(
                base,
                "low",
                solver,
                fe,
                loads,
                omega,
                drive[:start],
                law,
                HBConfig(orders[0], samples, backend),
                None,
            )
            rows = []
            for k in orders[1:]:
                row = dict(base, target=k, solved_ok=False, reference_ok=False)
                rows.append(row)
                if low is None:
                    continue
                cfg = HBConfig(k, samples, backend)
                b = drive[: k + 1]
                trial = None
                before = solver.factorizations
                timings = Timings()
                begin = perf_counter()
                try:
                    trial = solver.predict(
                        omega, b, law, cfg, low, refine=refine, timing_hook=timings
                    )
                except _FAILURES as exc:
                    row["prediction_error"] = str(exc)
                row["probe_ms"] = 1e3 * (perf_counter() - begin)
                row["probe_factors"] = solver.factorizations - before
                guesses = {}
                if trial is not None:
                    row["predict_ms"] = 1e3 * timings.summary()["contact.predict"][1]
                    row["retained_error"] = trial.retained_error
                    row["initial_error"] = trial.initial_error
                    row["frozen_error"] = trial.frozen_error
                    row["newton_error"] = trial.newton_error
                    row["tangent_error"] = trial.tangent_error
                    _band(row, "force", trial.reaction, start)
                    guesses["frozen"] = trial.frozen
                    if trial.newton is not None:
                        guesses["newton"] = trial.newton
                    if trial.refined is not None:
                        guesses["refined"] = trial.refined
                        row["refined_error"] = trial.refined_error
                    for name, d in guesses.items():
                        _band(row, name, d, start)
                        _observables(row, name, contact_cycle(law, d))

                # Never use a prediction as the reference initial state.
                actual = _correct(
                    row, "solved", solver, fe, loads, omega, b, law, cfg, _pad(low, len(b))
                )
                if actual is not None:
                    _band(row, "solved", actual, start)
                    row["low_distance"] = _distance(low, actual)
                    for name, d in guesses.items():
                        row[name + "_distance"] = _distance(d, actual)
                if compare_starts and "newton" in guesses:
                    # Compare only predicted residuals. The corrected solution is not used here.
                    seed = "newton"
                    if "refined" in guesses and row["refined_error"] < row["newton_error"]:
                        seed = "refined"
                    row["warm_start"] = seed
                    warm = _correct(
                        row, "warm", solver, fe, loads, omega, b, law, cfg, guesses[seed]
                    )
                    if warm is not None and actual is not None:
                        row["start_distance"] = _distance(warm, actual)

            # If the requested reference failed, keep the other results but no substitute.
            ref = rows[-1]
            for row in rows:
                if ref["solved_ok"]:
                    row["reference_ok"] = True
                    row["reference_loss"] = ref["solved_loss"]
                    row["reference_peak"] = ref["solved_normal_peak"]
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--orders", type=int, nargs="+", default=[3, 4, 5, 7, 11, 23])
    parser.add_argument("--frequencies", type=float, nargs="+", default=[0.7, 1.4, 2.1])
    parser.add_argument("--preloads", type=float, nargs="+", default=[-1.0, 0.15, 0.35, 0.5, 3.0])
    parser.add_argument("--backend", choices=["analytic", "ad"], default="analytic")
    parser.add_argument("--compare-starts", action="store_true")
    parser.add_argument(
        "--refine", action="store_true", help="One extra solve with the same tangent"
    )
    args = parser.parse_args()
    with record("contact-prediction", vars(args)) as folder:
        rows = []
        for row in study(**vars(args)):
            rows.append(row)
            if row["target"] == args.orders[-1]:
                fields = dict.fromkeys(k for r in rows for k in r)
                write_csv(folder / "predictions.csv", [fields | r for r in rows])
                print(
                    f"ω={row['omega']} P={row['preload']} H={row['target']} "
                    f"reference={'OK' if row['reference_ok'] else 'MISS'}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
