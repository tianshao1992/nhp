"""正压双切向粘滑的时域射击 / Hybrid modal shooting with two-component friction memory.

State (x, x', c) uses a phase derivative and force-valued offsets. Shooting
requires a strictly sticking section. A nonlinear replay may start on a
known sliding arc. No lift-off or grazing.
"""

from dataclasses import dataclass
from math import cos, tau

import numpy as np
from scipy.integrate import solve_ivp


class SwitchError(ArithmeticError):
    """Invalid section, contact regime or unresolved switching sequence."""


@dataclass(frozen=True)
class Passage:
    """At the forcing phase. Entries of events are (phase, point, now_slipping)."""

    initial: np.ndarray
    end: np.ndarray
    period: np.ndarray | None
    events: tuple
    min_normal: float
    drift: float
    trace: np.ndarray | None

    @property
    def error(self):
        return float(np.max(abs(self.end - self.initial)))

    @property
    def radius(self):
        """Spectral radius. A stability interpretation requires a closed orbit."""
        if self.period is None:
            raise ValueError("A tangent is required")
        return float(max(abs(np.linalg.eigvals(self.period))))


class Variation:
    """基轨道给定时的变分 / Real modal coordinates or complex spatial harmonics.

    Use conjugate transpose to return a contact load to complex modal coordinates.
    On sliding segments length, direction and loading come from the real orbit.
    """

    def __init__(self, k, d, ports, weights, law):
        values = k, d, weights
        if not all(np.isrealobj(a) and np.isfinite(a).all() for a in values):
            raise ValueError("Expected finite real modal data")
        k, d, w = [np.array(a, dtype=float) for a in values]
        b = np.asarray(ports, dtype=complex if np.iscomplexobj(ports) else float)
        if k.ndim != 1 or w.ndim != 1 or not k.size or not w.size:
            raise ValueError("Require at least one mode and one contact")
        self.n = n = len(k)
        self.m = m = len(w)
        if d.shape != k.shape or b.shape != (m, 3, n) or not np.isfinite(b).all():
            raise ValueError("Expected diagonal modes and (points,3,modes) ports")
        if min(k.min(), w.min(), law.preload, law.mu) <= 0 or d.min() < 0:
            raise ValueError("Positive stiffness, weights, friction and preload required")
        self.law = law
        self.normal = law.kn * b[:, 0]
        self.limit = law.mu * self.normal
        self.elastic = law.kt * b[:, 1:]
        self.size = 2 * (n + m)
        # Fixed offset: T=kt Bt x+c, N−P=kn Bn x. Only the c' rows switch.
        self.linear = a = np.zeros((self.size, self.size), dtype=b.dtype)
        a[:n, n : 2 * n] = np.eye(n)
        a[n : 2 * n, n : 2 * n] = -np.diag(d)
        tangents = (w[:, None, None] * b[:, 1:]).reshape(2 * m, n).conj().T
        a[n : 2 * n, :n] = (
            -np.diag(k)
            - (b[:, 0].conj().T * w) @ self.normal
            - tangents @ self.elastic.reshape(2 * m, n)
        )
        a[n : 2 * n, 2 * n :] = -tangents

    def _rows(self, active):
        return (2 * self.n + 2 * active[:, None] + np.arange(2)).ravel()

    def slide(self, change, flow, active, length, u, speed, lam):
        """δu = p δφ. Replace sliding rows of A Φ with δc' = −u δλ − λ p δφ."""
        n, width = self.n, flow.shape[1]
        rows = self._rows(active)
        elastic = self.elastic[active]
        p = u[:, ::-1] * [-1.0, 1.0]
        dt = elastic @ flow[:n] + flow[rows].reshape(-1, 2, width)
        angle = (p[:, None, :] @ dt)[:, 0] / length[:, None]
        dl = ((u[:, None, :] @ elastic)[:, 0] - self.limit[active]) @ flow[n : 2 * n]
        dl += (p * speed).sum(axis=1)[:, None] * angle
        dc = u[:, :, None] * dl[:, None, :] + (lam[:, None] * p)[:, :, None] * angle[:, None, :]
        change[rows] = -dc.reshape(-1, width)

    def entry(self, flow, j, u):
        """入滑盐跃 / Remove δ(|T|−R) with the rank-one event projection."""
        n = self.n
        block = slice(2 * n + 2 * j, 2 * n + 2 * j + 2)
        gap = (u @ self.elastic[j] - self.limit[j]) @ flow[:n] + u @ flow[block]
        flow[block] -= np.outer(u, gap)


class Cycle(Variation):
    """x'' + diag(d)x' + diag(k)x + Σ w Bᵀ[kn Bn x, kt Bt x + c] = f cos θ.

    ports[j] has rows (normal, tangent 1, tangent 2). Weights include
    any conversion from physical force to the mass-normalized phase equation.
    """

    def __init__(self, k, d, ports, force, weights, law, *, phase=0.0):
        if not np.isrealobj(ports) or not np.isrealobj(force):
            raise ValueError("The nominal orbit requires real modal data")
        super().__init__(k, d, ports, weights, law)
        if not np.isscalar(phase) or not np.isrealobj(phase) or not np.isfinite(phase):
            raise ValueError("Expected a real forcing phase")
        self.phase = phase
        self.force = np.array(force, dtype=float)
        if self.force.shape != (self.n,) or not np.isfinite(self.force).all():
            raise ValueError("Expected one finite force per mode")

    def trial(self, y):
        x = y[: self.n]
        normal = self.law.preload + self.normal @ x
        shear = self.elastic @ x + y[2 * self.n : self.size].reshape(self.m, 2)
        return normal, shear

    def _rhs(self, active, tangent):
        """Slip obeys c' = −λ u, λ = uᵀE' − R'."""
        n, size = self.n, self.size
        elastic = self.elastic[active]
        slope = self.limit[active]
        rows = self._rows(active)

        def rhs(t, y):
            state = y[:size]
            rate = self.linear @ state
            rate[n : 2 * n] += cos(t + self.phase) * self.force
            if tangent:
                flow = y[size:].reshape(size, size)
                change = self.linear @ flow
            if len(active):
                x, v = state[:n], state[n : 2 * n]
                trial = elastic @ x + state[rows].reshape(-1, 2)
                length = np.linalg.norm(trial, axis=1)
                if (length == 0).any():
                    raise SwitchError("Vanishing sliding traction")
                u = trial / length[:, None]
                speed = elastic @ v
                lam = (u * speed).sum(axis=1) - slope @ v
                rate[rows] = (-u * lam[:, None]).ravel()
                if tangent:
                    self.slide(change, flow, active, length, u, speed, lam)
            return np.concatenate((rate, change.ravel())) if tangent else rate

        return rhs

    def _guard(self, j, sliding):
        n = self.n
        block = slice(2 * n + 2 * j, 2 * n + 2 * j + 2)
        e, r = self.elastic[j], self.limit[j]
        r0 = self.law.mu * self.law.preload

        def event(t, y):
            u = e @ y[:n] + y[block]
            length = np.hypot(*u)
            if not sliding:
                return r0 + r @ y[:n] - length
            return (u @ e / length - r) @ y[n : 2 * n]

        event.terminal = True
        event.direction = -1
        return event

    def _switch(self, t, y, j, sliding, tangent):
        n = self.n
        normal, shear = self.trial(y)
        radius = self.law.mu * normal[j]
        if radius <= 0 or not np.linalg.norm(shear[j]):
            raise SwitchError("Loss of contact at a switch")
        u = shear[j] / np.linalg.norm(shear[j])
        slope = u @ self.elastic[j] - self.limit[j]
        v = y[n : 2 * n]
        if sliding:
            # At release λ=0, vector fields coincide. Only check λ' < 0.
            a = self.linear[n : 2 * n] @ y[: self.size] + cos(t + self.phase) * self.force
            p = np.array([-u[1], u[0]])
            if slope @ a + (p @ self.elastic[j] @ v) ** 2 / radius >= -1e-9:
                raise SwitchError("Non-transverse release")
        else:
            if slope @ v <= 1e-9:
                raise SwitchError("Non-transverse slip entry")
            if tangent:
                self.entry(y[self.size :].reshape(self.size, self.size), j, u)
        # Recover the constraint up to the time integration error.
        y[2 * n + 2 * j : 2 * n + 2 * j + 2] = radius * u - self.elastic[j] @ y[:n]

    def _monitor(self, states, sliding, rtol):
        """Check pressure, slip loading and constraint drift at accepted ODE knots."""
        n = self.n
        x, v = states[:n], states[n : 2 * n]
        pressure = self.law.preload + self.normal @ x
        if pressure.min() <= 128 * np.finfo(float).eps * self.law.preload:
            raise SwitchError("Loss of contact")
        traction = self.elastic @ x + states[2 * n : self.size].reshape(self.m, 2, -1)
        length = np.linalg.norm(traction, axis=1)
        gap = length - self.law.mu * pressure
        threshold = 100 * rtol * max(1.0, self.law.preload)
        gap[sliding] = abs(gap[sliding])
        if gap.max() > threshold:
            raise SwitchError("Unresolved friction constraint")
        if sliding.any():
            u = traction[sliding] / length[sliding, None]
            lam = (u * (self.elastic[sliding] @ v)).sum(axis=1) - self.limit[sliding] @ v
            if lam.min() < -threshold:
                raise SwitchError("Unresolved release")
        return pressure.min(), gap

    def _section(self, state, sliding, rtol):
        """Check the section without projecting an invalid starting history."""
        normal, shear = self.trial(state)
        radius = self.law.mu * normal
        length = np.linalg.norm(shear, axis=1)
        if np.any((radius - length)[~sliding] <= 1e-9):
            raise SwitchError("Sticking points must lie strictly inside the disk")
        if sliding.any():
            if (radius[sliding] <= 0).any() or (length[sliding] == 0).any():
                raise SwitchError("Loss of contact on the sliding section")
            if np.max(abs((length - radius)[sliding])) > 100 * rtol * max(1.0, self.law.preload):
                raise SwitchError("Sliding traction must lie on the friction circle")
            v = state[self.n : 2 * self.n]
            u = shear[sliding] / length[sliding, None]
            lam = (u * (self.elastic[sliding] @ v)).sum(axis=1) - self.limit[sliding] @ v
            if np.min(lam) <= 1e-9:
                raise SwitchError("Require outward loading on the sliding section")
        return normal.min()

    def run(
        self,
        initial,
        *,
        tangent=True,
        rtol=1e-10,
        steps=64,
        samples=0,
        initial_sliding=None,
        trace_at=None,
    ):
        """One period. steps limits ODE step size, samples records a uniform trace on [0,2π).

        Instead of uniform samples, trace_at accepts ordered phases in [0,2π).
        This changes only dense-output evaluation, not the adaptive steps.
        For tangent=False, initial_sliding may specify a boolean mask of active
        contacts. Both ends must have this same mask, away from switches.
        """
        if (
            not 1e-13 <= rtol <= 1e-5
            or type(steps) is not int
            or steps < 8
            or type(samples) is not int
            or samples < 0
        ):
            raise ValueError("Invalid integration controls")
        if (
            np.shape(initial) != (self.size,)
            or not np.isrealobj(initial)
            or not np.isfinite(initial).all()
        ):
            raise ValueError("Expected a real state (x, x', c)")
        state = np.array(initial, dtype=float)
        mask = np.zeros(self.m, bool) if initial_sliding is None else np.asarray(initial_sliding)
        if mask.dtype != np.bool_ or mask.shape != (self.m,):
            raise ValueError("Expected one boolean per contact point")
        if tangent and mask.any():
            raise ValueError("A sliding cut supports only nonlinear replay")
        minimum = self._section(state, mask, rtol)
        y = np.r_[state, np.eye(self.size).ravel()] if tangent else state.copy()
        if trace_at is None:
            grid = tau * np.arange(samples) / samples if samples else None
        else:
            grid = np.asarray(trace_at)
            if grid.dtype.kind not in "iuf":
                raise ValueError("Expected real phases in trace_at")
            # Compare to the float64 switch times at the same precision.
            grid = grid.astype(float, copy=False)
            if (
                samples
                or grid.ndim != 1
                or not grid.size
                or not np.all((grid >= 0) & (grid < tau))
                or not np.all(grid[1:] > grid[:-1])
            ):
                raise ValueError("Use samples or strictly increasing trace_at phases in [0,2π)")
            samples = len(grid)
        trace = np.empty((samples, self.size)) if samples else None
        sliding = mask.copy()
        guards = [self._guard(j, active) for j, active in enumerate(sliding)]
        events = []
        start = drift = 0.0
        for _ in range(32 * self.m + 1):
            solution = solve_ivp(
                self._rhs(np.flatnonzero(sliding), tangent),
                (start, tau),
                y,
                method="DOP853",
                rtol=rtol,
                atol=0.02 * rtol,
                max_step=tau / steps,
                events=guards,
                dense_output=bool(samples),
            )
            if not solution.success:
                raise SwitchError(solution.message)
            end = solution.t[-1]
            if end <= start + 1e-11:
                raise SwitchError("Unresolved coincident switches")
            pressure, gap = self._monitor(solution.y, sliding, rtol)
            minimum = min(minimum, pressure)
            drift = max(drift, gap.max())
            if samples:
                index = (grid >= start) & (grid < end)
                if index.any():
                    trace[index] = solution.sol(grid[index])[: self.size].T
            y = solution.y[:, -1].copy()
            if not solution.status:
                break
            j = next(i for i, times in enumerate(solution.t_events) if len(times))
            self._switch(end, y, j, sliding[j], tangent)
            sliding[j] = not sliding[j]
            guards[j] = self._guard(j, sliding[j])
            events.append((end, j, bool(sliding[j])))
            start = end
        else:
            raise SwitchError("Too many slip events")
        if not np.array_equal(sliding, mask):
            raise SwitchError("Contact states changed at the period cut")
        self._section(y, sliding, rtol)
        flow = y[self.size :].reshape(self.size, self.size) if tangent else None
        return Passage(state, y[: self.size], flow, tuple(events), minimum, drift, trace)

    def shoot(self, seed, *, steps=64, rtol=1e-10, tol=1e-9, limit=5):
        """局部校正 / Keep the number of slip arcs at every point unchanged."""
        if type(limit) is not int or limit < 0 or not 0 < tol < 1:
            raise ValueError("Invalid shooting controls")
        initial = seed
        counts = None
        for i in range(limit + 1):
            result = self.run(initial, steps=steps, rtol=rtol)
            arcs = np.bincount([j for _, j, entry in result.events if entry], minlength=self.m)
            if (arcs == 0).any():
                raise SwitchError("Free memory at a permanently stuck point")
            if counts is not None and not np.array_equal(counts, arcs):
                raise SwitchError("Changed slip topology during shooting")
            counts = arcs
            jac = np.eye(self.size) - result.period
            if np.linalg.svd(jac, compute_uv=False)[-1] < 1e-9:
                raise SwitchError("Singular periodic shooting matrix")
            if result.error <= tol:
                return result
            if i < limit:
                initial = result.initial + np.linalg.solve(jac, result.end - result.initial)
        raise SwitchError("Periodic state did not close")
