"""刚度折回和漏滑 / Fixed-frequency stiffness continuation of an installed joint."""

import argparse
from dataclasses import replace
from math import tau

import numpy as np
from scipy import sparse

from nhp.continuation.section import correct_section, locate_section, section_events, trace_sections
from nhp.forces.jenkins import ClosureError, Law
from nhp.harmonic.jenkins import pairs
from papers.shroud import Anchor, Case, Sector, Surface

from .installation import PAPER, assemble, history, response, verify

OVERLAP = (0.15, -0.2)  # µm


def specimen(harmonics=3, samples=64, mu=0.3):
    """Three physical DOFs, two patches. Use the sector assembly and its energy checks."""
    if type(harmonics) is not int or harmonics < 1:
        raise ValueError("Positive harmonic order required")
    values = np.array([1.2, 1.5, 1.8]) * 1e6
    b = np.vstack((np.eye(3), np.diag([0.8, 1.2, 1.0])))
    b[0, 1] = 0.2
    rows = np.vstack([b, [0.5, 0.7, 1.0]])
    frame = Sector(
        sparse.eye(3, format="csr"),
        sparse.diags(values, format="csr"),
        sparse.csr_matrix(rows),
        np.array([0.0, 0.0, 0.5]),
    )
    hz = 106.0
    model = Anchor(
        Surface(np.array([0.4, 0.6]), sparse.eye(6, format="csr")),
        Law(0.5, 0.4, 0.11, mu, samples),
        [frame.direct(tau * hz * h) for h in range(harmonics + 1)],
        [(values, rows)] * 2,
        hz,
    )
    return [frame, frame], model


def stiffness_events(linearize, path, targets):
    """Re-solve all bracketed intersections of a log-stiffness branch."""
    tests = {"fold": lambda p: p.tangent[-1]}
    for k in targets:
        label = "k=" + np.format_float_positional(float(k), trim="-")
        if not 0 < k < np.inf or label in tests:
            raise ValueError("Need distinct, positive target stiffnesses")
        tests[label] = lambda p, k=k: p.state[-1] - np.log(k)
    return section_events(linearize, path, tests)


class StiffnessPath:
    """z = [q/µm, log(kn / (1 N/µm))]. Hold the free fit fixed and reassemble."""

    def __init__(self, model, overlap):
        self.model = model
        self.overlap = np.asarray(overlap)
        self.shape = model.balance(model.ref).shape
        self.normal_columns = model.surf.project(model.base[:1])[0][0].real[:, ::3]

    def mount(self, eta):
        if not np.isfinite(eta) or abs(eta) > 40:
            raise ArithmeticError("Trial stiffness left the search range")
        law = replace(self.model.law, kn=np.exp(eta))
        return assemble(replace(self.model, law=law), self.overlap)

    def linearize(self, z):
        joint = self.mount(z[-1])
        model = joint.total
        lin = model.balance(model.ref).linearize(z[:-1].reshape(self.shape))
        # The free normal overlap stays fixed. Tangential offsets follow the installation.
        a = joint.static
        dn = a.derivative(a.load / a.stiffness)
        offset = (self.normal_columns @ dn).reshape(-1, 3)
        column = model.law.kn * lin.partials["kn"]
        column[:, 1:, 0] -= offset[:, 1:]
        return lin.residual.ravel(), lin.jacobian, column.ravel()

    def start(self):
        eta = np.log(self.model.law.kn)
        case = response(self.mount(eta).total, self.model.ref)
        q = pairs(case.orbit.displacement.reshape(len(self.model.base), -1))
        return correct_section(self.linearize, np.r_[q.ravel(), eta], np.r_[np.zeros(q.size), 1.0])

    def trace(self, stop, step=0.08, limit=800):
        """Preserve reversals. Reject large corrections and sudden tangent rotations."""
        if not self.model.law.kn < stop < np.inf or not 0 < step < 1:
            raise ValueError("Need a higher target stiffness and step in (0,1)")
        return trace_sections(
            self.linearize,
            self.start(),
            lambda p: p.state[-1] >= np.log(stop),
            step=step,
            limit=limit,
            retry_errors=(ArithmeticError, ClosureError),
        )

    def check(self, frames, point):
        """Verify both representations and the net load, including at a fold."""
        z = point.state
        joint = self.mount(z[-1])
        q = z[:-1].reshape(self.shape)
        total = joint.total
        orbit = total.balance(total.ref).orbit(q, point.steps)
        other = Case(total.surf, total.law, orbit, total.grid)
        inc = joint.incremental
        qi = q.copy()
        qi[:, 0, 0] -= joint.shift()[0]
        # At a fold the fixed-kn Jacobian is singular. Replay the coordinate change directly.
        actual = Case(inc.surf, inc.law, inc.balance(inc.ref).orbit(qi), inc.grid)
        checks = verify(frames, joint, inc.ref, actual, other)
        return dict(kn=np.exp(z[-1]), residual_um=point.residual, **checks)


def study(harmonics, samples, mu, targets, *, step=0.08, continuous=False, stop=None):
    frames, model = specimen(harmonics, samples, mu)
    path = StiffnessPath(model, OVERLAP)
    stop = max(targets) if stop is None else stop
    if min(targets) < model.law.kn or max(targets) > stop:
        raise ValueError("Choose target stiffnesses between the initial value and stop")
    points = list(path.trace(stop, step))
    refined = StiffnessPath(history.continuous(model), OVERLAP) if continuous else None
    rows = []
    for label, p in stiffness_events(path.linearize, points, targets):

        def record(current, point):
            row = dict(event=label, method=current.model.law.method, **current.check(frames, point))
            rows.append(row)
            print(label, row["method"], row["kn"], row["work_uJ"], row["violation_N"], flush=True)

        record(path, p)
        if refined:
            if label == "fold":
                # Independently relocate the continuous fold near the sampled prediction.
                ends = [
                    correct_section(refined.linearize, p.state + s * p.tangent, p.tangent)
                    for s in (-0.01, 0.01)
                ]
                other = locate_section(refined.linearize, *ends, lambda r: r.tangent[-1])
            else:
                normal = np.zeros_like(p.state)
                normal[-1] = 1
                other = correct_section(refined.linearize, p.state, normal)
            record(refined, other)
    return points, rows


def main():
    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmonics", type=int, default=3)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--mu", type=float, default=0.3)
    parser.add_argument("--step", type=float, default=0.08)
    parser.add_argument("--stop", type=float, help="Trace beyond any suspected folds")
    parser.add_argument("--targets", nargs="+", type=float, default=[50, 100, 192, 1e4])
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    path, rows = study(**vars(args))
    name = f"stiffness_h{args.harmonics}_n{args.samples}_mu{args.mu:g}"
    table(PAPER, name, rows)
    table(
        PAPER,
        name + "_path",
        [
            dict(
                kn=np.exp(p.state[-1]),
                dlogk=p.tangent[-1],
                residual_um=p.residual,
                normal_um=np.hypot(*p.state[1:3]),
                steps=p.steps,
            )
            for p in path
        ],
    )


if __name__ == "__main__":
    main()
