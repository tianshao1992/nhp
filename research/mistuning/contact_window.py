"""窄稳定窗口 / Time-domain folds, interior sliding grazes and fixed-frequency returns."""

import argparse
from dataclasses import dataclass
from math import tau

import numpy as np

from .contact import SCATTER, Structure
from .contact_path import normal_trough
from .contact_return import (
    KN,
    SIGN,
    Basis,
    Cycle,
    EventMismatch,
    Orbit,
    Return,
    fold,
    gain,
    newmark,
    same_sequence,
)


class _Stationary(Cycle):
    """One auxiliary event N'=0 inside a slip interval. Leave the sliding state unchanged."""

    def switch(self, j, before, after):
        if before == after and after in SIGN:
            return self.dn[j], np.zeros(self.size + 3)
        return super().switch(j, before, after)


@dataclass
class Grazing:
    hz: float
    cycle: Cycle
    shot: Return
    joint: int
    slip: str
    index: int
    time: float
    acceleration: float
    slope: float
    derivative: np.ndarray

    def predict(self, delta_hz, *, insert=True):
        """N* ≈ slope Δf + acceleration (θ−θ_min)² / 2. Predict two roots on the open side."""
        c, j, k = self.cycle, self.joint, self.index
        orb = self.shot.orbit
        y = np.r_[orb.initial, np.insert(orb.times, k, self.time)] + delta_hz * self.derivative
        times = np.delete(y[c.size :], k)
        changes = orb.changes
        if insert and self.slope * delta_hz < 0:
            half = np.sqrt(-2 * self.slope * delta_hz / self.acceleration)
            window = y[c.size + k] + np.array([-half, half])
            times = np.insert(times, k, window)
            changes = changes[:k] + ((j, "open"), (j, self.slip)) + changes[k:]
        return Orbit(y[: c.size], times, changes)

    def fixed(self, delta_hz, *, insert=True, steps=2048):
        """Re-solve after moving off grazing. Reject a schedule that omits a known opening."""
        if not np.isfinite(delta_hz) or delta_hz == 0:
            raise ValueError("Choose a nonzero local frequency offset")
        c = self.cycle
        trial = Cycle(c.basis, self.hz + delta_hz, c.p, c.phase, c.modes)
        orbit = self.predict(delta_hz, insert=insert)
        result = trial.shoot(orbit, steps=steps, tol=2e-12)
        if (self.slope * delta_hz < 0) != (result.open_fraction[self.joint] > 0):
            raise ArithmeticError("Sampled checks missed the predicted change of contact state")
        return trial, result

    def follow(self, frequencies):
        """Start near the graze. Reuse the last orbit only on the same side of the event."""
        previous = 0.0
        for f in frequencies:
            delta = f - self.hz
            if delta * previous <= 0:
                c, shot = self.fixed(delta)
            else:
                c = Cycle(c.basis, f, c.p, c.phase, c.modes)
                shot = c.shoot(shot.orbit, tol=2e-12)
            previous = delta
            yield f, c, shot


def grazing(modes, hz, preload, q, joint, *, df=0.005, tol=2e-12, maxiter=8):
    """Solve periodicity, switches, N*=0 and dN*/dθ=0 on the closed side of a simple graze."""
    if not (
        isinstance(joint, (int, np.integer))
        and 0 <= joint < 8
        and 0 < df < hz
        and 0 < tol < 1e-6
        and maxiter > 0
    ):
        raise ValueError("Invalid joint, frequency or Newton controls")
    phase, margin = normal_trough(q[joint], preload[joint], KN)
    if abs(margin) > 1e-5:
        raise ValueError("Initialise at a frequency-domain grazing point")
    # 只在初值中消除近零开口 / The physical preload and the time equations stay unchanged.
    seed = q.copy()
    seed[joint, 0, 0, 1] += (1e-8 - margin) / KN
    c, start = modes.initial(hz, preload, seed)
    time = (phase - c.phase) % tau
    k = int(np.searchsorted(start.times, time))
    slip = c.modes[joint]
    for j, after in start.changes[:k]:
        if j == joint:
            slip = after
    if slip not in SIGN or any(j == joint and m == "open" for j, m in start.changes):
        raise ArithmeticError("Expected a single onset of separation inside sliding")
    changes = start.changes[:k] + ((joint, slip),) + start.changes[k:]
    n = c.size
    y = np.r_[start.initial, np.insert(start.times, k, time)]

    def equations(z, f):
        model = _Stationary(modes, f, preload, c.phase, c.modes)
        trial = Orbit(z[:n], z[n:], changes)
        r, jac, *_ = model.propagate(trial, sample=(k, model.trial[joint]))
        jac[:n, :n] -= np.eye(n)
        return r, jac

    for _ in range(maxiter):
        r, jac = equations(y, hz)
        col = (equations(y, hz + df)[0] - equations(y, hz - df)[0]) / (2 * df)
        if max(abs(r)) <= tol:
            break
        correction = np.linalg.solve(np.column_stack((jac, col)), -r)
        y += correction[:-1]
        hz += correction[-1]
    else:
        raise ArithmeticError("Grazing correction did not converge")
    # N'=0 supplies the moving stationary phase. Drop only the N*=0 constraint.
    derivative = np.linalg.solve(jac[:-1], -col[:-1])
    slope = col[-1] + jac[-1] @ derivative
    acceleration = jac[n + k, n + k]
    probe = _Stationary(modes, hz, preload, c.phase, c.modes)
    trial = Orbit(y[:n], y[n:], changes)
    value = probe.propagate(trial, sample=(k, probe.de[joint]))[0][-1]
    if min(acceleration, abs(slope), SIGN[slip] * value) <= 1e-8:
        raise ArithmeticError("Degenerate minimum or competing slip switch")
    model = Cycle(modes, hz, preload, c.phase, c.modes)
    orbit = Orbit(y[:n], np.delete(y[n:], k), start.changes)
    shot = model.shoot(orbit, tol=tol)
    return Grazing(hz, model, shot, joint, slip, k, y[n + k], acceleration, slope, derivative)


def inspect(c, shot, steps, *, neutral=False, eps=1e-6):
    """Check the actual return, including sliding memory and the response to perturbations."""
    lam = np.linalg.eigvals(shot.matrix)
    print(
        "rho",
        max(abs(lam)),
        "outside",
        sum(abs(lam) > 1 + 1e-7),
        "residual",
        shot.error,
        "events",
        len(shot.orbit.times),
        flush=True,
    )
    if steps:
        z = newmark(c, shot.orbit.initial, steps)
        print(
            "Newmark",
            steps,
            max(abs(z.end - shot.orbit.initial)),
            z.work_error,
            same_sequence(shot.orbit, z),
        )
        if not same_sequence(shot.orbit, z):
            raise EventMismatch("The unperturbed replay misses an event. Refine the time step.")
        # 步长与扰动半径独立变化 / Keep the chosen perturbation explicit in the report.
        print(
            "eps, multiplier, gain and direction error",
            eps,
            gain(c, shot, steps, neutral=neutral, eps=eps),
        )


def main():
    from .contact_slice import WINDOWS, slice_events

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=WINDOWS, default="narrow")
    parser.add_argument("--order", type=int, default=47)
    parser.add_argument("--modes", nargs="+", type=int, default=[96])
    parser.add_argument("--step", type=float, default=0.02)
    parser.add_argument("--newmark", type=int, default=0)
    parser.add_argument(
        "--eps", type=float, default=1e-6, help="Initial state perturbation for Newmark"
    )
    parser.add_argument("--offset", type=float)
    args = parser.parse_args()
    if args.offset is None:
        args.offset = 1e-7 if args.window == "corner" else 1e-5
    if not 0 < args.eps < np.inf:
        parser.error("Use a positive finite perturbation")
    if not (args.offset > 0 and min(args.modes) > 0 and (not args.newmark or args.newmark >= 16)):
        parser.error("Use positive offsets, modal counts and either 0 or at least 16 steps")
    model = Structure(SCATTER)
    base = Basis(model, max(208, max(args.modes)))
    joint = WINDOWS[args.window].joint - 1
    _, branch, events = next(slice_events(model, [args.order], step=args.step, window=args.window))
    failures = 0
    for count in args.modes:
        m = base.project(count)
        for label, section in events:
            f = branch.frequency(section.state)
            q = section.state[:-1].reshape(branch.shape)
            p = branch.preload
            print("modes", count, label, "HB", f, flush=True)
            try:
                if label == "fold":
                    turn = fold(m, f, p, q, fixed_start=False)
                    print("fold", turn.hz, "curvature", turn.curvature, "crossing", turn.crossing)
                    inspect(turn.cycle, turn.shot, args.newmark, neutral=True, eps=args.eps)
                elif label == "grazing":
                    hit = grazing(m, f, p, q, joint)
                    print(
                        "grazing",
                        hit.hz,
                        hit.acceleration,
                        hit.slope,
                        "closed-side rho",
                        hit.shot.radius,
                    )
                    for sign in (-1, 1):
                        try:
                            c, t = hit.fixed(sign * args.offset)
                            print("offset", sign * args.offset, "opening", t.open_fraction[joint])
                            inspect(c, t, args.newmark, eps=args.eps)
                        except (ArithmeticError, np.linalg.LinAlgError) as exc:
                            failures += 1
                            print("failed offset", sign * args.offset, exc)
                elif label == "cut":
                    c, initial = m.initial(f, p, q)
                    inspect(c, c.shoot(initial, tol=2e-12), args.newmark, eps=args.eps)
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                failures += 1
                print("failed", label, exc, flush=True)
    if failures:
        raise SystemExit(f"{failures} checks failed. See individual events above.")


if __name__ == "__main__":
    main()
