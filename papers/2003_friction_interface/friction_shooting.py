"""双切向摩擦和分离 / Event shooting on the intermittent three-DOF contact branch."""

import argparse
from math import cos, exp, log, sin, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from .friction_replay import Replay, perturbations, save, seeds


class Events:
    """Special regime: patch 2 stays open, each closure sticks then slides until lift-off."""

    def __init__(self, model, *, panels=48, rtol=1e-10, tail=1e-6, local_contact=False):
        if not 0 < model.mu < np.inf or not 0 < model.kn < np.inf:
            raise ValueError("Positive friction and normal stiffness required")
        if (
            type(panels) is not int
            or panels < 8
            or not 1e-13 <= rtol <= 1e-5
            or not 0 < tail < 0.01
        ):
            raise ValueError("Invalid phase panels, tolerance or slip cutoff")
        if type(local_contact) is not bool:
            raise ValueError("Expected a boolean local_contact flag")
        self.local_contact = local_contact
        self.m = model
        self.B, self.E = model.B[0], model.kt * model.B[1:3]
        self.r = model.mu * model.kn
        self.Q = model.Q[:, :3]
        self.rtol, self.tail, self.panels = rtol, tail, panels

    def gap(self, y):
        return self.m.delta[0] + self.B @ y[:3]

    def flow(self, y, t, shear, pressure):
        x, v = y[:3], y[3:6]
        m = self.m
        f = cos(t) * m.drive - m.D @ v
        a = f - m.K @ x - self.Q[:, 0] * pressure
        a -= self.Q[:, 1:] @ shear
        out = np.empty(12)
        out[:3], out[3:6] = v, a
        out[6] = m.area[0] * (shear @ (m.B[1:3] @ v))
        out[7] = f @ (m.mass @ v)
        out[8] = self.B @ x * cos(t)
        out[9] = self.B @ x * sin(t)
        out[10] = 1
        out[11] = 0  # Irreversible friction work accumulates only on sliding arcs.
        return out

    def cycle(self, initial, phase, *, closures=None, durations=None):
        """Return [x,v,friction work,net work,cosine,sine,θ,slip work] and absolute arc times.

        If supplied, durations collects each sliding interval including its linear tail.
        The local_contact variant measures this interval from a zero clock.
        """
        m = self.m
        if (
            np.shape(initial) != (6,)
            or not np.isrealobj(initial)
            or not np.isfinite(initial).all()
            or not np.isscalar(phase)
            or not np.isrealobj(phase)
            or not np.isfinite(phase)
        ):
            raise ValueError("Need six real initial coordinates and a finite phase")
        phase %= tau
        y = np.r_[initial, np.zeros(6)]
        y[10] = phase
        end = phase + tau
        if self.gap(y) >= 0 or m.B[3] @ y[:3] + m.delta[1] >= 0:
            raise ArithmeticError("Section needs open contact")
        steps = []
        zero = np.zeros(2)

        def integrate(rhs, y, span, event=None, direction=None, origin=None):
            def turning(_, u):
                return self.B @ u[3:6]

            def second(_, u):
                return m.B[3] @ u[3:6]

            if event is not None:
                event.terminal, event.direction = True, direction
            sol = solve_ivp(
                rhs,
                (0, span),
                y,
                events=[turning, second] if event is None else [turning, second, event],
                method="DOP853",
                max_step=1.0 if event is None else tau / self.panels,
                rtol=self.rtol,
                atol=0.005 * self.rtol,
            )
            # Only the sticking displacement may be relative to the closure.
            x = sol.y[:3] if origin is None else sol.y[:3] + origin[:3, None]
            if (
                not sol.success
                or not np.isfinite(sol.y).all()
                or np.max(m.B[3] @ x + m.delta[1]) >= -1e-8
            ):
                raise ArithmeticError("Unresolved arc or second contact")
            # A step can hide two crossings. Inspect extrema before accepting the arc.
            for u in sol.y_events[1]:
                pos = u[:3] if origin is None else origin[:3] + u[:3]
                if m.B[3] @ pos + m.delta[1] >= -1e-8:
                    raise ArithmeticError("Second contact near closure")
            for u in sol.y_events[0]:
                gap = self.gap(u) if origin is None else self.gap(origin) + self.B @ u[:3]
                if (1 if direction == 1 else -1) * gap >= -1e-10:
                    raise ArithmeticError("Unresolved normal extremum")
            return sol.y[:, -1], sol.status == 1

        for _ in range(12):

            def close(_, y):
                return self.gap(y)

            def free(_, y):
                return self.flow(y, y[10], zero, 0.0)

            y, hit = integrate(free, y, end - y[10], close, 1)
            if not hit:
                if self.gap(y) >= 0:
                    raise ArithmeticError("Unresolved end contact")
                return y, steps
            base = y.copy()
            if closures is not None:
                closures.append(np.r_[cos(y[10]), sin(y[10]), y[:6]])
            c = self.r * (self.B @ y[3:6]) - np.linalg.norm(self.E @ y[3:6])
            if c <= 0:
                raise ArithmeticError("Immediate slip on recontact")

            local = self.local_contact
            gap0 = self.gap(base)
            if local:
                if abs(gap0) > 5e-14:
                    raise ArithmeticError("Unresolved closure gap")
                y[:3] = 0.0

            def gap(z):
                # Carry the actual event residual. Do not project the closure.
                return gap0 + self.B @ z[:3] if local else self.gap(z)

            def traction(z):
                return self.E @ (z[:3] if local else z[:3] - base[:3])

            def stick(_, z):
                physical = z
                if local:
                    physical = z.copy()
                    physical[:3] += base[:3]
                return self.flow(physical, z[10], traction(z), m.kn * gap(z))

            def yield_surface(s, z):
                if s == 0:
                    return c
                return (self.r * gap(z) - np.linalg.norm(traction(z))) / s

            y, hit = integrate(stick, y, end - y[10], yield_surface, -1, base if local else None)
            if not hit:
                raise ArithmeticError("Missing slip entry")
            start = y[10]
            u = traction(y)
            # R = μ kn h. Check resolution on the terms used to form the gap.
            initial_gap = np.linalg.norm(u) / self.r
            scale = max(abs(m.delta[0]), np.max(abs(y[:3])))
            if local:
                scale = max(abs(gap0), np.max(abs(y[:3])), np.sum(abs(self.B * y[:3])))
            if (
                initial_gap < 4096 * np.spacing(scale)
                or abs(gap(y) - initial_gap) > 1e-10 * initial_gap + 5e-14
            ):
                raise ArithmeticError("Indeterminate friction radius")
            if local:
                y[:3] += base[:3]
                y[10] = 0.0

            # σ = log(h_entry / h) eliminates 1/h from the angle equation.
            def slide(s, z):
                h = initial_gap * exp(-s)
                speed = self.B @ z[3:6]
                if speed >= -1e-8:
                    raise ArithmeticError("Nonmonotone unloading or grazing")
                u = np.array([cos(z[-1]), sin(z[-1])])
                rate = self.E @ z[3:6]
                plastic_rate = rate @ u - self.r * speed
                if plastic_rate <= 0:
                    raise ArithmeticError("Unload during slip")
                theta = start + z[10] if local else z[10]
                dy = h * self.flow(z, theta, self.r * h * u, m.kn * h)
                # 独立耗散积分 / R (u·q' - R'/kt) dθ, no elastic contribution.
                dy[11] = m.area[0] * self.r * h**2 * plastic_rate / m.kt
                return -np.r_[dy, (u[0] * rate[1] - u[1] * rate[0]) / self.r] / speed

            z, _ = integrate(slide, np.r_[y, np.arctan2(u[1], u[0])], -log(self.tail))
            y = z[:-1]
            h = initial_gap * self.tail
            if abs(self.gap(y) - h) > max(1e-12, self.rtol):
                raise ArithmeticError("Inconsistent gap on the unloading arc")
            dt = -h / (self.B @ y[3:6])
            if local:
                elapsed = y[10] + dt
                y[10] += start
            y = y + dt * free(0, y)
            if not local:
                elapsed = y[10] - start
            # With a wrapped open cut, all reported event phases lie in [0, 4π).
            # Use its coarsest spacing for local time so changing the period cut
            # cannot make the same short interval easier to accept.
            scale = 2 * tau if local else max(1.0, abs(y[10]))
            if elapsed < 64 * np.spacing(scale):
                raise ArithmeticError("Slip too short to resolve")
            if y[10] >= end:
                raise ArithmeticError("Slip across period cut")
            steps.append((base[10], start, y[10], dt))
            if durations is not None:
                durations.append(elapsed)
        raise ArithmeticError("Too many switches")

    def solve(self, seed, phase, eps=1e-6):
        if not 0 < eps < 1:
            raise ValueError("Positive perturbation smaller than one required")

        def residual(x):
            return self.cycle(x, phase)[0][:6] - x

        ans = root(residual, seed, method="hybr", options=dict(xtol=1e-10, eps=1e-14))
        row = self.measure(ans.x, phase, eps)
        return ans.x, dict(**row, move_um=max(abs(ans.x - seed)), nfev=ans.nfev)

    def measure(self, x, phase, eps=1e-6):
        """Check a closed orbit without repeating a fixed-stiffness solve at a fold."""
        if self.local_contact:
            durations = []
            y, times = self.cycle(x, phase, durations=durations)
        else:
            y, times = self.cycle(x, phase)
            durations = [b - a for _, a, b, _ in times]
        defect = max(abs(y[:6] - x))
        if not defect < 1e-8:
            raise ArithmeticError(f"Unresolved shooting defect {defect}")
        if not times:
            raise ArithmeticError("No closure on this orbit")

        # At an all-open cut the contact springs store no energy.
        def energy(z):
            return 0.5 * (z[3:6] @ self.m.mass @ z[3:6] + z[:3] @ self.m.mass @ self.m.K @ z[:3])

        error = (y[7] - energy(y) + energy(x)) * self.m.scale - y[6]
        limit = min(1e-8, 0.01 * y[6])
        if not (y[6] > 0 and abs(error) <= limit and abs(y[6] - y[11]) <= limit):
            raise ArithmeticError("Inconsistent frictional work")
        d = perturbations(x, eps)
        diff = [self.cycle(x + v, phase) for v in np.vstack((d, -d))]
        if any(len(t) != len(times) for _, t in diff):
            raise ArithmeticError("Different switching counts")
        plus, minus = np.split(np.array([f[:6] for f, _ in diff]), 2)
        phi = (plus - minus).T / (2 * eps)
        roots = np.linalg.eigvals(phi)
        return dict(
            closure_um=defect,
            fold_det=np.linalg.det(np.eye(6) - phi),
            flip_det=np.linalg.det(np.eye(6) + phi),
            near_plus=min(abs(roots - 1)),
            near_minus=min(abs(roots + 1)),
            normal_um=np.hypot(*y[8:10]) / np.pi,
            work_uJ=y[6],
            slip_work_uJ=y[11],
            balance_uJ=abs(error),
            radius=max(abs(roots)),
            arcs=len(times),
            slip_rad=min(durations),
            tail_rad=max(t[-1] for t in times),
        )


def accuracy(refine):
    if refine:
        return dict(panels=96, rtol=1e-12, tail=1e-7), 5e-7
    return {}, 1e-6


def closure_distance(a, b):
    """Compare all closure phases and six physical states, allowing different period cuts."""
    if len(a) != len(b) or not len(a):
        return np.inf
    return min(np.max(abs(a - np.roll(b, j, axis=0))) for j in range(len(a)))


def study(*, refine=False, until=1e6, step=0.2, harmonics=15, extra=(), local_contact=False):
    """Correct HB seeds independently, then continue the primary k=192 orbit in log k."""
    if not 1e4 <= until <= 1e12 or not 0.01 <= step <= 0.4:
        raise ValueError("Expected a stiffness endpoint in [1e4,1e12] and a log step in [0.01,0.4]")
    controls, eps = accuracy(refine)
    controls["local_contact"] = local_contact

    def solve(trial, state, phase):
        with np.errstate(over="raise", invalid="raise"):
            return Events(trial, **controls).solve(state, phase, eps=eps)

    # 同一轨道可从不同的全开截面起算。按闭合事件对齐，不按幅值或初值去重。
    seen = {}

    def match(trial, x, phase, index):
        closures = []
        Events(trial, **controls).cycle(x, phase, closures=closures)
        at_k = seen.setdefault(round(trial.kn), [])
        for prior, other in at_k:
            distance = closure_distance(np.asarray(closures), other)
            if distance < 1e-7:
                return dict(duplicate_of=prior, event_distance=distance)
        at_k.append((index, np.asarray(closures)))
        return dict(duplicate_of="", event_distance="")

    start = []
    index = 0
    for h in dict.fromkeys([harmonics, *extra]):
        for trial, seed, phase, normal, work in seeds(h, [50, 192, 1e4]):
            index += 1
            k = round(trial.kn)
            meta = dict(
                source="HB",
                seed=index,
                H=h,
                kn=k,
                phase=phase,
                hb_normal_um=normal,
                hb_work_uJ=work,
            )
            try:
                x, row = solve(trial, seed, phase)
                identity = match(trial, x, phase, index)
            except ArithmeticError as exc:
                yield dict(**meta, failure=str(exc))
                continue
            yield dict(**meta, **row, **identity, failure="")
            if h == harmonics and k == 192 and not identity["duplicate_of"] and row["arcs"] == 3:
                start.append((x, phase))
    if len(start) != 1:
        yield dict(
            source="path",
            kn=192,
            failure=f"Need one distinct three-arc start at 192, found {len(start)}",
        )
        return
    [(state, phase)] = start
    previous = 192
    goals = [10.0**n for n in range(3, 13) if 10.0**n < until]
    for goal in [*goals, until]:
        count = int(np.ceil(log(goal / previous) / step))
        for k in np.geomspace(previous, goal, count + 1)[1:]:
            meta = dict(source="path", kn=k, phase=phase)
            try:
                trial = Replay(k)
                new, row = solve(trial, state, phase)
                if row["arcs"] != 3 or max(abs(new - state)) > 0.1:
                    raise ArithmeticError("Recheck the branch with a smaller stiffness step")
            except ArithmeticError as exc:
                yield dict(**meta, failure=str(exc))
                return
            state = new
            identity = match(trial, state, phase, "path") if k == 1e4 else {}
            yield dict(**meta, **row, **identity, failure="")
        previous = goal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument(
        "--local-contact", action="store_true", help="Use closure increments and elapsed slip phase"
    )
    parser.add_argument("--until", type=float, default=1e6)
    parser.add_argument("--step", type=float, default=0.2)
    parser.add_argument("--harmonics", type=int, default=15)
    parser.add_argument(
        "--extra", type=int, nargs="+", default=[], help="Additional HB seed orders"
    )
    args = parser.parse_args()
    name = f"friction_shooting_h{args.harmonics}" + ("_fine" if args.refine else "")
    if args.local_contact:
        name += "_local"
    if args.extra:
        name += "_multi"
    rows = []
    for row in study(**vars(args)):
        rows.append(row)
        print(
            row["source"],
            row["kn"],
            row["failure"]
            or f"W={row['work_uJ']:.10g} ρ={row['radius']:.9g} Δθ={row['slip_rad']:.4g}",
            flush=True,
        )
        save(name, rows)
    if rows[-1]["failure"]:
        raise SystemExit("Stiffness path unresolved, inspect the last row")


if __name__ == "__main__":
    main()
