"""无摩擦双斑块 / Check harmonic truncation against physical-coordinate shooting."""

import argparse
from math import tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from nhp.continuation.section import correct_section, section_events, trace_sections
from papers.disk import ALPHA, BETA

from .stiffness import OVERLAP, PAPER, StiffnessPath, specimen, stiffness_events

TARGETS = (50, 192)
STOP = 310
QUADRATURE = np.polynomial.legendre.leggauss(48)


class Shooting:
    """X = [x, dx/dθ] in µm, z = [X(0), log(kn)]. Retain all physical DOFs."""

    def __init__(self, panels=64, rtol=2e-11, *, extrema=False):
        if type(panels) is not int or panels < 1 or not 1e-13 <= rtol < 1:
            raise ValueError("Need a positive panel count and relative tolerance in [1e-13,1)")
        self.panels, self.rtol = panels, rtol
        self.extrema = extrema
        frames, model = specimen(1, mu=0)
        frame, omega = frames[0], tau * model.ref
        self.delta = np.asarray(OVERLAP)
        self.area = model.surf.area
        self.B = frame.ports[:-1:3].toarray()
        f = frame.ports[-1].toarray().ravel()
        mass, stiffness = frame.mass.toarray(), frame.stiffness.toarray()
        damping = ALPHA * mass + BETA * stiffness
        self.n = n = len(mass)

        def solve(load):
            return np.linalg.solve(mass, load) / omega**2

        # 无冲量。X' = A X + F cos(θ) − kn Q [Bx + δ]₊.
        self.A = np.block(
            [[np.zeros((n, n)), np.eye(n)], [-solve(stiffness), -omega * solve(damping)]]
        )
        self.F = np.r_[np.zeros(n), 1e6 * solve(f)]
        self.Q = np.vstack([np.zeros((n, len(self.B))), 1e6 * solve(self.B.T * self.area)])
        u = 1e6 * np.linalg.solve(frame.dynamic(omega).toarray(), f)
        self.seed = np.r_[u.real, -u.imag, np.log(model.law.kn)]

    def crossing(self, j, closed, start=None):
        """Stop once, then reverse the direction after switching the contact state."""

        def gap(theta, y):
            x = y.reshape(2 * self.n, -1)[:, 0]
            value = self.delta[j] + self.B[j] @ x[: self.n]
            # Remove the known root at restart without moving the trajectory.
            if start is None:
                return value
            if theta == start:
                return self.B[j] @ x[self.n :]
            return value / (theta - start)

        gap.terminal = True
        gap.direction = -1 if closed else 1
        return gap

    def turning(self, j):
        """同时检查极大、极小值。An integration step can skip two zeros."""

        def rate(theta, y):
            return self.B[j] @ y.reshape(2 * self.n, -1)[self.n :, 0]

        return rate

    def first_event(self, result, active, events):
        """Use a wrong-side extremum to bracket a previously missed first crossing."""
        end = result.t[-1]
        switches, turns = result.t_events[: len(active)], result.t_events[len(active) :]
        j = next((i for i, times in enumerate(switches) if len(times)), None)
        for i, times in enumerate(turns):
            a = result.t[0]
            for t in times:
                if t >= end:
                    break
                gap = self.delta[i] + self.B[i] @ result.sol(t).reshape(2 * self.n, -1)[: self.n, 0]
                if abs(gap) < 1e-12:
                    raise ArithmeticError("Unresolved grazing contact")
                if (gap > 0) != active[i]:
                    if a >= t or gap * events[i](a, result.sol(a)) >= 0:
                        raise ArithmeticError("Unresolved contact before an extremum")
                    end = brentq(lambda theta: events[i](theta, result.sol(theta)), a, t)
                    j = i
                    break
                a = t
        return end, j

    def integrate(self, z, *, keep=False):
        """联合积分 [X, Φ, b] / Propagate state, initial-state and log-stiffness variations."""
        if z.shape != self.seed.shape or not np.isrealobj(z) or not np.isfinite(z).all():
            raise ValueError("Expected a finite real shooting state")
        if abs(z[-1]) > 40:
            raise ArithmeticError("Trial stiffness left the search range")
        k, n = np.exp(z[-1]), self.n
        Y = np.column_stack([z[:-1], np.eye(2 * n), np.zeros(2 * n)])
        active = self.B @ z[:n] + self.delta > 0
        arcs, t, last = [], 0.0, None
        for _ in range(60):
            # On this arc the force depends affinely on X and linearly on kn.
            dA = np.zeros_like(self.A)
            dA[:, :n] = -k * (self.Q * active) @ self.B
            c = -k * (self.Q * active) @ self.delta
            L = self.A + dA

            def rhs(theta, y):
                state = y.reshape(Y.shape)
                dy = L @ state
                dy[:, 0] += c + self.F * np.cos(theta)
                dy[:, -1] += dA @ state[:, 0] + c
                return dy.ravel()

            events = [
                self.crossing(j, on, t if self.extrema and j == last else None)
                for j, on in enumerate(active)
            ]
            if self.extrema:
                events += [self.turning(j) for j in range(len(active))]
            result = solve_ivp(
                rhs,
                (t, tau),
                Y.ravel(),
                method="DOP853",
                rtol=self.rtol,
                atol=0.05 * self.rtol,
                max_step=tau / self.panels,
                dense_output=keep or self.extrema,
                events=events,
            )
            if not result.success:
                raise ArithmeticError("Integration failed")
            end, j = self.first_event(result, active, events)
            if end - t < 1e-11:
                raise ArithmeticError("Repeated event")
            y = result.sol(end) if end < result.t[-1] else result.y[:, -1]
            Y = y.reshape(Y.shape)
            if keep:
                arcs.append((t, end, active.copy(), result.sol))
            if end >= tau:
                return Y, arcs
            # The vector field is continuous at zero force. No saltation jump.
            gaps = self.B @ Y[:n, 0] + self.delta
            if np.count_nonzero(abs(gaps) < 1e-10) != 1 or abs(self.B[j] @ Y[n:, 0]) < 1e-9:
                raise ArithmeticError("Unresolved simultaneous or grazing contact")
            active[j] = not active[j]
            last = j
            t = end
        raise ArithmeticError("Too many contact switches")

    def linearize(self, z):
        Y, _ = self.integrate(z)
        return Y[:, 0] - z[:-1], Y[:, 1:-1] - np.eye(2 * self.n), Y[:, -1]

    def trace(self, step=0.08):
        normal = np.zeros_like(self.seed)
        normal[-1] = 1
        first = correct_section(self.linearize, self.seed, normal)
        return trace_sections(
            self.linearize, first, lambda p: p.state[-1] >= np.log(STOP), step=step
        )

    def flips(self, path):
        """Locate real −1 multiplier crossings. These alone do not establish a 2T branch."""

        def test(p):
            Y, _ = self.integrate(p.state)
            return np.linalg.det(Y[:, 1:-1] + np.eye(2 * self.n))

        return section_events(self.linearize, path, {"flip": test})

    def direct(self, z, periods=1):
        """不分段复算 / Integrate the positive-part law directly without event logic."""
        if type(periods) is not int or periods < 1:
            raise ValueError("Expected a positive integer period count")

        def rhs(theta, x):
            compression = np.maximum(self.B @ x[: self.n] + self.delta, 0)
            return self.A @ x + self.F * np.cos(theta) - np.exp(z[-1]) * self.Q @ compression

        result = solve_ivp(
            rhs,
            (0, periods * tau),
            z[:-1],
            method="DOP853",
            max_step=tau / 1024,
            t_eval=tau * np.arange(1, periods + 1),
            rtol=2e-12,
            atol=1e-13,
        )
        if not result.success:
            raise ArithmeticError("Direct replay failed")
        return result.y.T

    def replay(self, z):
        return np.max(abs(self.direct(z)[0] - z[:-1]))

    def measure(self, point):
        """Compare exactly the first normal harmonic and area-weighted open fraction."""
        z = point.state
        Y, arcs = self.integrate(z, keep=True)
        s, w = QUADRATURE
        coeff, opening = 0j, 0.0
        for a, b, closed, sol in arcs:
            theta = 0.5 * (a + b) + 0.5 * (b - a) * s
            x = sol(theta).reshape(*Y.shape, len(s))[: self.n, 0]
            gaps = self.B @ x + self.delta[:, None]
            if np.any(np.where(closed[:, None], -gaps, gaps) > 1e-9):
                raise ArithmeticError("Missed a contact crossing, reduce the integration step")
            coeff += ((b - a) / tau * w * np.exp(-1j * theta)) @ (self.B[0] @ x)
            opening += (b - a) / tau * (self.area @ ~closed)
        phi = Y[:, 1:-1]
        multipliers = np.linalg.eigvals(phi)
        return dict(
            kn=np.exp(z[-1]),
            normal_um=abs(coeff),
            open_area_time=opening,
            residual_um=np.max(abs(Y[:, 0] - z[:-1])),
            radius=np.max(abs(multipliers)),
            to_plus_one=np.min(abs(multipliers - 1)),
            to_minus_one=np.min(abs(multipliers + 1)),
            switches=len(arcs) - 1,
        )


def study(orders=(3, 7, 15, 41), *, step=0.08, panels=64, rtol=2e-11):
    """Follow the soft-contact branch independently in each discretization."""
    if not 0 < step < 1 or any(type(h) is not int or h < 1 for h in orders):
        raise ValueError("Need a step in (0,1) and positive integer harmonic orders")
    if len(set(orders)) != len(orders):
        raise ValueError("Duplicate harmonic order")
    shot = Shooting(panels, rtol)
    points = list(shot.trace(step))
    curves = {"shooting": [shot.measure(p) for p in points]}
    rows = []
    for events in (stiffness_events(shot.linearize, points, TARGETS), shot.flips(points)):
        for label, p in events:
            replay = shot.replay(p.state)
            if not replay < 1e-7:
                raise ArithmeticError(f"{label} failed the direct replay ({replay:g} µm)")
            rows.append(
                dict(
                    method="shooting",
                    event=label,
                    **shot.measure(p),
                    replay_um=replay,
                    field_bound_N=None,
                )
            )
    for h in orders:
        frames, model = specimen(h, max(128, 2 * h + 1), mu=0)
        branch = StiffnessPath(model, OVERLAP)
        path = list(branch.trace(STOP, step))
        name = f"H{h}"
        curves[name] = [
            dict(kn=np.exp(p.state[-1]), normal_um=np.hypot(*p.state[1:3])) for p in path
        ]
        for label, p in stiffness_events(branch.linearize, path, TARGETS):
            check = branch.check(frames, p)
            rows.append(
                dict(
                    method=name,
                    event=label,
                    kn=check["kn"],
                    normal_um=np.hypot(*p.state[1:3]),
                    open_area_time=check["open_area_time"],
                    residual_um=p.residual,
                    field_bound_N=check["field_bound_N"],
                )
            )
    return curves, rows


def main():
    from matplotlib import colormaps

    from papers.output import plot, save, table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", nargs="*", type=int, default=[3, 7, 15, 41])
    parser.add_argument("--step", type=float, default=0.08)
    parser.add_argument("--panels", type=int, default=64)
    parser.add_argument("--rtol", type=float, default=2e-11)
    args = parser.parse_args()
    curves, rows = study(**vars(args))
    for row in rows:
        print(row["method"], row["event"], row["kn"], row["normal_um"])
    table(PAPER, "normal_shooting", rows)
    table(PAPER, "normal_shooting_path", curves["shooting"])
    fig, (left, right) = plot()
    for i, (name, path) in enumerate(curves.items()):
        k = [r["kn"] for r in path]
        color = colormaps["tab10"](i % 10) if i else "black"
        left.plot(
            k,
            [r["normal_um"] for r in path],
            label=name,
            color=color,
            linestyle="-" if i else "--",
            zorder=2 if i else 3,
        )
        if name == "shooting":
            right.plot(k, [r["radius"] for r in path])
    for label, marker in (("fold", "o"), ("flip", "^")):
        for ax, value in ((left, "normal_um"), (right, "radius")):
            hits = [r for r in rows if r["method"] == "shooting" and r["event"] == label]
            ax.scatter(
                [r["kn"] for r in hits],
                [r[value] for r in hits],
                marker=marker,
                label=label,
                zorder=4,
            )
    left.set(title="First normal harmonic", ylabel="Amplitude (µm)", ylim=(0, 0.48))
    right.set(title="Shooting stability", ylabel="Spectral radius")
    right.axhline(1, color="0.4", linestyle="--")
    for ax in (left, right):
        ax.set(xlabel="Normal stiffness (N/µm)", xscale="log", xlim=(5, STOP))
        ax.legend(fontsize=9, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(PAPER, "normal_shooting", fig)


if __name__ == "__main__":
    main()
