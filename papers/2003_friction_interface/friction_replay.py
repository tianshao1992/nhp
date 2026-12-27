"""分离接触的周期复核 / Central differences on a fully open section."""

import argparse
from math import tau

import numpy as np

from nhp.continuation.section import correct_section
from nhp.harmonic.jenkins import phasors

from .normal_shooting import Shooting
from .stiffness import OVERLAP, PAPER, StiffnessPath, history, specimen, stiffness_events


def perturbations(state, eps):
    """Reject a collapsed stencil before interpreting a zero column as stability."""
    if not 64 * np.spacing(max(1.0, max(abs(state)))) < eps < 1:
        raise ValueError("Choose a resolvable perturbation smaller than one")
    return np.eye(6) * eps


class Replay:
    """One drive period in phase θ. Columns are independent states [x, dx/dθ]."""

    def __init__(self, kn, mu=0.3):
        if not 0 < kn < np.inf:
            raise ValueError("Positive normal stiffness required")
        shot = Shooting()
        (frame, _), model = specimen(1, mu=mu)
        self.kn, self.mu, self.kt = kn, model.law.mu, model.law.kt
        self.B = frame.ports[:-1].toarray()
        self.area = shot.area
        self.K = -shot.A[3:, :3]
        self.D = -shot.A[3:, 3:]
        self.drive = shot.F[3:]
        self.mass = frame.mass.toarray()
        self.scale = (tau * model.ref) ** 2 / 1e6
        self.Q = np.linalg.solve(self.mass, self.B.T * np.repeat(self.area, 3)) / self.scale
        self.delta = np.asarray(OVERLAP)

    def propagate(self, initial, phase, steps, *, align=True, impulse=None):
        """Propagate a batch. With aligned shear increments, also correct impulses by default."""
        if impulse is None:
            impulse = align
        if impulse and not align:
            raise ValueError("Impulse correction requires aligned increments")
        if (
            type(steps) is not int
            or steps < 64
            or not np.isscalar(phase)
            or not np.isrealobj(phase)
            or not np.isfinite(phase)
        ):
            raise ValueError("Expected a finite forcing phase and at least 64 steps")
        initial = np.asarray(initial)
        if (
            initial.ndim != 2
            or initial.shape[0] != 6
            or not initial.shape[1]
            or not np.isrealobj(initial)
            or not np.isfinite(initial).all()
        ):
            raise ValueError("Expected real finite state columns of length six")
        dt = tau / steps
        x0, v = np.split(initial, 2, axis=0)
        force = self.drive[:, None] * np.cos(phase + dt * np.arange(steps + 1))
        eye = np.eye(3)
        lhs = eye + dt * self.D / 2
        A = np.linalg.solve(lhs, 2 * eye - dt**2 * self.K)
        B = np.linalg.solve(lhs, dt * self.D / 2 - eye)
        C = np.linalg.solve(lhs, -(dt**2) * self.Q)
        drive = np.linalg.solve(lhs, dt**2 * force)
        gap = self.B[::3] @ x0 + self.delta[:, None]
        if np.max(gap) >= 0:
            raise ArithmeticError("Initial cut must be open at all patches")
        x = x0 + dt * v + dt**2 / 2 * (force[:, :1] - self.K @ x0 - self.D @ v)
        shear = np.zeros((2, 2, x.shape[1]))
        contact = np.empty((2, 3, x.shape[1]))
        trace = np.empty((steps + 1, 3))
        trace[0] = x0[:, 0]
        work = 0.0
        slip = closed = 0
        for i in range(1, steps + 1):
            trace[i] = x[:, 0]
            prev = gap
            gap = self.B[::3] @ x + self.delta[:, None]
            if i in (1, steps - 1, steps) and np.max(gap) >= 0:
                raise ArithmeticError("Need an open step on both sides of the section")
            other = A @ x + B @ x0 + drive[:, i : i + 1]
            if np.any(gap > 0) or np.any(prev > 0):
                compression = np.maximum(gap, 0)
                # α 是该步闭合比例 / Linear crossing, at most one switch per patch and step.
                extent = np.maximum(prev, 0) + compression
                alpha = extent / np.maximum(abs(prev) + abs(gap), 1e-300)
                dq = (self.B @ (x - x0)).reshape(2, 3, -1)[:, 1:]
                if align:
                    dq *= alpha[:, None]
                trial = shear + self.kt * dq
                limit = self.mu * self.kn * compression
                norm = np.hypot(*trial.transpose(1, 0, 2))
                current = np.minimum(1, limit / np.maximum(norm, 1e-300))[:, None] * trial
                work += 0.5 * (
                    self.area @ np.sum((shear[:, :, 0] + current[:, :, 0]) * dq[:, :, 0], axis=1)
                )
                closed += np.count_nonzero(gap[:, 0] > 0)
                slip += np.count_nonzero((limit[:, 0] > 0) & (norm[:, 0] > limit[:, 0]))
                contact[:, 0] = self.kn * compression
                contact[:, 1:] = current
                if impulse:
                    # Remove excess trapezoidal impulse from the preceding interval.
                    # 补偿只进入运动方程。库仑半径和滑块历史仍取真实节点力。
                    extra = (1 - alpha) / 2
                    contact[:, 0] -= extra * self.kn * extent
                    contact[:, 1:] -= extra[:, None] * (shear + current)
                other += C @ contact.reshape(6, -1)
                shear = current
            if i == steps:
                return np.vstack([x, (other - x0) / (2 * dt)]), trace, work, closed, slip
            x0, x = x, other

    def energy(self, trace, phase, work):
        """Drive and viscous work in µJ, independent of the integrated shear work."""
        x = trace[:-1]
        dt = tau / len(x)
        v = (np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)) / (2 * dt)
        force = np.cos(phase + dt * np.arange(len(x)))[:, None] * self.drive
        momentum = v @ self.mass
        supplied = dt * self.scale * np.sum(force * momentum)
        damping = dt * self.scale * np.sum((v @ self.D.T) * momentum)
        return dict(
            input_uJ=supplied,
            damping_uJ=damping,
            work_uJ=work,
            balance_uJ=abs(supplied - damping - work),
        )

    def solve(self, seed, phase, steps, *, align=True, impulse=None, eps=1e-7):
        """Fixed forcing phase. The all-open cut carries no independent contact history."""
        if impulse is None:
            impulse = align
        if not 0 < eps < 1 or np.shape(seed) != (6,) or not np.isrealobj(seed):
            raise ValueError("Expected a real six-vector and 0 < eps < 1")
        state = np.array(seed, dtype=float)
        for iteration in range(12):
            d = perturbations(state, eps)
            initial = np.column_stack([state, state[:, None] + d, state[:, None] - d])
            end, trace, work, closed, slip = self.propagate(
                initial, phase, steps, align=align, impulse=impulse
            )
            if not np.isfinite(end).all():
                raise ArithmeticError("Unresolved time integration")
            defect = end[:, 0] - state
            plus, minus = end[:, 1:7], end[:, 7:]
            phi = (plus - minus) / (2 * eps)
            if max(abs(defect)) < 1e-8:
                q = self.B[0] @ trace[:-1].T
                opened = trace[:-1] @ self.B[::3].T + self.delta <= 0
                return state, dict(
                    steps=steps,
                    aligned=align,
                    impulse=impulse,
                    eps=eps,
                    iterations=iteration,
                    normal_um=abs(np.fft.rfft(q)[1]) * 2 / steps,
                    **self.energy(trace, phase, work),
                    radius=max(abs(np.linalg.eigvals(phi))),
                    sided_error=np.max(abs(plus + minus - 2 * end[:, :1])) / eps,
                    closure_um=max(abs(defect)),
                    move_um=max(abs(state - seed)),
                    open_area_time=opened.mean(axis=0) @ self.area,
                    switches=np.count_nonzero(opened != np.roll(opened, 1, axis=0)),
                    closed=closed,
                    slip=slip,
                )
            state += np.linalg.solve(np.eye(6) - phi, defect)
        raise ArithmeticError("Time shooting did not converge")


def seeds(h, targets, mu=0.3):
    """Use HB only for initialization. Translate each cut to a fully open phase."""
    _, model = specimen(h, max(128, 2 * h + 1), mu=mu)
    if not len(targets) or any(not model.law.kn < t < np.inf for t in targets):
        raise ValueError("Need finite stiffnesses above the branch start")
    path = StiffnessPath(model, OVERLAP)
    points = list(path.trace(max(310, max(targets))))
    refined = StiffnessPath(history.continuous(model), OVERLAP)
    for name, p in stiffness_events(path.linearize, points, targets):
        if name == "fold":
            continue
        normal = np.zeros_like(p.state)
        normal[-1] = 1
        other = correct_section(refined.linearize, p.state, normal)
        z = other.state
        total = refined.mount(z[-1]).total
        k = total.law.kn
        q = z[:-1].reshape(refined.shape)
        orbit = total.balance(model.ref).orbit(q)
        coeff = phasors(q)
        trial = Replay(k, mu)
        # 三个独立方向完全决定物理位移 / Invert the first full-rank patch only.
        local = coeff[:, 0].copy()
        local[0] -= total.surf.offset[0]
        x = np.linalg.solve(trial.B[:3], local.T)
        n = np.arange(h + 1)
        theta = tau * np.arange(256) / 256
        motion = (x @ np.exp(1j * np.outer(n, theta))).real
        gap = trial.B[::3] @ motion + trial.delta[:, None]
        phase = theta[np.argmin(gap.max(axis=0))]
        state = (np.vstack([x, 1j * n * x]) @ np.exp(1j * n * phase)).real
        yield trial, state, phase, abs(coeff[1, 0, 0]), orbit.work.sum()


def attempt(trial, seed, phase, steps, align, impulse, eps):
    """Keep failed discretizations in the same table as successful cuts."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            _, row = trial.solve(seed, phase, steps, align=align, impulse=impulse, eps=eps)
        return dict(**row, failure="")
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(steps=steps, aligned=align, impulse=impulse, eps=eps, failure=str(exc))


def phase_check(steps, eps=1e-6):
    """无摩擦基准 / Same orbit at two cuts separated by half a time step."""
    shot = Shooting(extrema=True)
    points = list(shot.trace(step=0.14))
    (root,) = [p for name, p in stiffness_events(shot.linearize, points, [192]) if name != "fold"]
    result = shot.measure(root)
    _, arcs = shot.integrate(root.state, keep=True)
    a, b, _, sol = max((arc for arc in arcs if not arc[2].any()), key=lambda arc: arc[1] - arc[0])
    trial = Replay(result["kn"], mu=0)
    for n in steps:
        for shift in (0.0, 0.5):
            phase = (a + b) / 2 + shift * tau / n
            seed = sol(phase).reshape(6, -1)[:, 0]
            for corrected in (False, True):
                row = attempt(trial, seed, phase, n, True, corrected, eps)
                yield dict(
                    kn=trial.kn,
                    mu=0,
                    phase=phase,
                    shift=shift,
                    event_radius=result["radius"],
                    event_normal_um=result["normal_um"],
                    **row,
                )


def study(harmonics, targets, steps, eps=1e-6):
    for index, (trial, seed, phase, normal, work) in enumerate(seeds(harmonics, targets)):
        for n in steps:
            for align, impulse in [(False, False), (True, False), (True, True)]:
                row = attempt(trial, seed, phase, n, align, impulse, eps)
                yield dict(
                    kn=trial.kn,
                    mu=trial.mu,
                    phase=phase,
                    seed=index,
                    hb_normal_um=normal,
                    hb_work_uJ=work,
                    **row,
                )


def save(name, rows):
    from papers.output import table

    # Failed rows need empty cells regardless of which case came first.
    fields = dict.fromkeys(key for row in rows for key in row)
    table(PAPER, name, [fields | row for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmonics", type=int, default=15)
    parser.add_argument("--steps", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--targets", type=float, nargs="+", default=[50, 192, 1e4])
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument(
        "--phase-check", action="store_true", help="Run only the frictionless two-cut reference"
    )
    args = parser.parse_args()
    if args.phase_check:
        name = "friction_replay_phase"
        source = phase_check(args.steps, args.eps)
    else:
        name = f"friction_replay_h{args.harmonics}"
        source = study(args.harmonics, args.targets, args.steps, args.eps)
    rows = []
    for row in source:
        print(
            row["kn"],
            row["steps"],
            row["aligned"],
            row["impulse"],
            row["failure"] or row["radius"],
            flush=True,
        )
        rows.append(row)
    save(name, rows)


if __name__ == "__main__":
    main()
