"""超大刚度下的反力回代 / Compare two reaction vectors at exactly the same displacement."""

import argparse

import numpy as np

from nhp.continuation.section import correct_section
from nhp.forces.jenkins import ClosureError
from nhp.harmonic.jenkins import pairs
from papers.shroud import Case, RecoveryError, recover

from .installation import PAPER, history
from .stiffness import OVERLAP, StiffnessPath, specimen, stiffness_events


def compare(frames, model, q):
    """At a regular point compare F(q_new) with F(q_old)+D(q_old) Δq."""
    eq = model.balance(model.ref)
    updated, defect = eq.mixed_step(q)
    z = updated.displacement.reshape(eq.free.shape)
    replay = eq.orbit(pairs(z))
    differences = []
    for name, orbit in [("replay", replay), ("mixed", updated)]:
        case = Case(model.surf, model.law, orbit, model.grid)
        try:
            [(_, check)] = recover(frames, model.ref, [case])
            status = "passed"
        except RecoveryError as error:
            check, status = error.checks, "rejected"
        metrics = case.metrics()
        if metrics["violation_N"] > 1e-9:
            status = "false_stick"
        differences.append(
            dict(
                kn=model.law.kn,
                method=model.law.method,
                transfer=name,
                status=status,
                force_change_N=defect,
                step_um=np.max(abs(pairs(z) - q)),
                **metrics,
                **check,
            )
        )
    return pairs(z), differences


def extend(frames, path, state, end, step):
    """After both turns use log steps. Verify the mixed force at every accepted step."""
    start = state[-1]
    q = state[:-1].reshape(path.shape)
    count = max(1, int(np.ceil(abs(end - start) / step)))
    for eta in np.linspace(start, end, count + 1)[1:]:
        model = path.mount(eta).total
        eq = model.balance(model.ref)
        for iteration in range(10):
            lin = eq.linearize(q)
            dq = lin.solve(lin.residual)
            if np.max(abs(dq)) < 1e-10:
                try:
                    q, rows = compare(frames, model, q)
                except ArithmeticError as error:
                    # Near a short arc the quadratic force error may still exceed tolerance.
                    if iteration == 9 or np.array_equal(q, q - dq):
                        raise ArithmeticError(f"kn={model.law.kn:g}: {error}") from error
                    q = q - dq
                    continue
                if rows[-1]["status"] != "passed":
                    raise ArithmeticError(f"kn={model.law.kn:g}: {rows[-1]['status']}")
                break
            q = q - dq
        else:
            raise ArithmeticError(f"Newton failed at kn={model.law.kn:g}")
    return np.r_[q.ravel(), end], rows


def study(harmonics, samples, targets, *, rtol=1e-13, extend_from=None, step=0.25):
    """Use return mapping only for prediction. Never replace a failed continuous check."""
    if not len(targets) or not np.all(np.isfinite(targets)) or min(targets) < 300:
        raise ValueError("Use regular stiffness targets above both folds (at least 300 N/µm)")
    if extend_from is not None and not (
        300 <= extend_from <= max(targets) and 0 < step < 1 and np.all(np.diff(targets) > 0)
    ):
        raise ValueError("Use increasing targets, a regular starting point and 0 < step < 1")
    frames, model = specimen(harmonics, samples)
    path = StiffnessPath(model, OVERLAP)
    reference = StiffnessPath(history.continuous(model, rtol=rtol), OVERLAP)
    points = []
    try:
        points.extend(path.trace(extend_from if extend_from is not None else max(targets)))
    except (ArithmeticError, ClosureError) as error:
        print("Incomplete predictor:", error)

    def seed(k):
        for a, b in zip(points, points[1:]):
            if a.state[-1] < np.log(k) <= b.state[-1]:
                for name, p in stiffness_events(path.linearize, [a, b], [k]):
                    if name != "fold":
                        n = np.zeros_like(p.state)
                        n[-1] = 1
                        initial = p.state.copy()
                        initial[-1] = np.log(k)
                        return correct_section(reference.linearize, initial, n).state
        raise ArithmeticError("Target not reached")

    previous = None
    for k in targets:
        label = f"k={k:g}"
        try:
            if extend_from is not None and k > extend_from:
                if previous is None:
                    previous = seed(extend_from)
                previous, rows = extend(frames, reference, previous, np.log(k), step)
            else:
                z = seed(k)
                model = reference.mount(z[-1]).total
                _, rows = compare(frames, model, z[:-1].reshape(path.shape))
            for row in rows:
                print(
                    label,
                    row["transfer"],
                    row["status"],
                    row["reaction_N"],
                    row["work_uJ"],
                    flush=True,
                )
                yield row
        except (ArithmeticError, ClosureError) as error:
            print(label, "unresolved", error, flush=True)
            yield dict(
                kn=k, method="continuous", transfer="", status="unresolved", reason=str(error)
            )


def main():
    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmonics", type=int, default=7)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--rtol", type=float, default=1e-13)
    parser.add_argument("--extend-from", type=float, help="Switch to regular log steps here")
    parser.add_argument("--step", type=float, default=0.25)
    parser.add_argument("--targets", type=float, nargs="+", default=[1e4, 1e5, 1e6, 1e7, 1e8])
    args = parser.parse_args()
    rows = list(study(**vars(args)))
    fields = dict.fromkeys(k for row in rows for k in row)
    name = f"mixed_h{args.harmonics}_n{args.samples}_tol{args.rtol:g}"
    if args.extend_from is not None:
        name += f"_from{args.extend_from:g}_step{args.step:g}"
    table(PAPER, name, [fields | row for row in rows])


if __name__ == "__main__":
    main()
