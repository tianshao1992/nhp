"""八叶盘交替分离轨道 / Transverse Floquet test of the H8 normal modal reduction.

EO4 sets the forcing, not the admissible perturbations. In a two-sector
periodic contact pattern, orders r and r+4 scatter into one another.
Only the area-averaged normal law is included, with one lift-off per joint.
"""

from dataclasses import dataclass
from math import atan2, hypot, pi, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig, expm
from scipy.optimize import brentq, linear_sum_assignment

from papers.disk import ALPHA, BETA, modes
from papers.orbits import KN

PAPER = "2018_instability_boundary"


@dataclass
class Family:
    """单个波数的法向模态 / Mass-normalized modes in the normal symmetry family."""

    lam: np.ndarray
    jump: np.ndarray
    force: np.ndarray


def normal_modes(count, *, split=1, solver="scipy"):
    """Retain the lowest count modes per order with dominant normal jump."""
    result = []
    for k in range(5):
        m = modes(k, split=split, solver=solver)
        axial, normal, load = m.shapes
        ix = np.flatnonzero(abs(normal) > abs(axial))
        if not 1 <= count <= len(ix):
            raise ValueError(f"order {k} requires 1..{len(ix)} normal modes")
        ix = ix[:count]
        # 模态相位使法向投影为正 / Same real jump for conjugate orders k and 8-k.
        jump = abs(normal[ix])
        force = np.zeros(count)
        if k == 4:
            force = np.sign(normal[ix]) * load[ix]
        result.append(Family(m.values[ix], jump, force))
    return result


@dataclass
class Orbit:
    d: float
    p: float
    phase: float
    dp_dd: float
    state: np.ndarray
    defect: float


class Pair:
    """波数对 (r,r+4) / Alternating local contact states couple these two orders."""

    def __init__(self, families, frequency, r):
        if not (0 < frequency < np.inf) or r not in range(4):
            raise ValueError("positive frequency and r in 0..3 required")
        self.r = r
        self.frequency = frequency
        a, b = families[r], families[4 - r]
        lam = np.r_[a.lam, b.lam]
        B = np.array([np.r_[a.jump, b.jump], np.r_[a.jump, -b.jump]])
        self.B = B
        n = self.n = len(lam)
        signs = np.r_[np.ones(len(a.lam)), -np.ones(len(b.lam))]
        self.shift = np.diag(np.tile(signs, 2))
        w = tau * frequency
        D = np.diag((ALPHA + BETA * lam) / w)
        K = np.diag(lam / w**2)
        scale = 1e6 / w**2

        def matrix(jumps):
            effective = K + (KN * scale / 2) * jumps.T @ jumps
            return np.block([[np.zeros_like(K), np.eye(n)], [-effective, -D]])

        self.open = matrix(B[:1])
        self.closed = matrix(B)
        if r == 0:
            # 外载相位未知 / Augment by cos(θ+φ), −sin(θ+φ), and the constant preload.
            self.outside = np.zeros((2 * n + 3, 2 * n + 3))
            self.outside[-3, -2] = 1
            self.outside[-2, -3] = -1
            self.outside[n : 2 * n, -3] = scale * np.r_[a.force, b.force]
            self.inside = self.outside.copy()
            self.inside[: 2 * n, : 2 * n] = self.closed
            self.outside[: 2 * n, : 2 * n] = self.open
            self.outside[n : 2 * n, -1] = scale * B[1] / 2

    def half(self, d):
        """半周传播与相移 / M=(S V)². The normal force is continuous at a crossing."""
        if not 0 < d < pi:
            raise ValueError("require 0 < separation angle < π")
        return self.shift @ expm(self.closed * (pi - d)) @ expm(self.open * d)

    def spectrum(self, d):
        return np.linalg.eigvals(self.half(d)) ** 2

    def rho(self, d):
        return max(abs(self.spectrum(d)))

    def sensitivity(self, orbit):
        """固定频率的 dρ/dp / Differentiate the shifted half map on a regular branch."""
        if abs(orbit.dp_dd) < 1e-8:
            raise ValueError("singular preload derivative at a fold")
        left = self.shift @ expm(self.closed * (pi - orbit.d))
        right = expm(self.open * orbit.d)
        dH = left @ (self.open - self.closed) @ right
        nu, u, v = eig(left @ right, left=True)
        active = np.flatnonzero(max(abs(nu)) - abs(nu) < 1e-8)
        slopes = []
        for i in active:
            if np.count_nonzero(abs(nu - nu[i]) < 1e-7) > 1:
                raise ValueError("multiple half-period multiplier")
            wi = u[:, i].conj()
            dnu = (wi @ dH @ v[:, i]) / (wi @ v[:, i])
            slopes.append(2 * (nu[i].conj() * dnu).real)
        if np.ptp(slopes) > 1e-7:
            raise ValueError("competing dominant multipliers")
        return slopes[0] / orbit.dp_dd

    def at_preload(self, p, low, high):
        """Select a branch by its separation-angle bracket."""
        d = brentq(lambda t: self.orbit(t, samples=0).p - p, low, high)
        return self.orbit(d)

    def orbit(self, d, samples=256):
        """Solve at unit preload, then normalize the excitation and recover p."""
        if self.r != 0 or not 0 < d < pi:
            raise ValueError("base orbit requires pair 0 and 0 < d < π")
        if samples and samples < 2:
            raise ValueError("need at least 2 sample intervals for a crossing check")
        n = self.n
        start = np.eye(2 * n + 3)
        close = expm(self.outside * d)
        end = expm(self.inside * (pi - d)) @ close
        opening = start[-1] + KN * self.B[1] @ start[:n]
        system = np.vstack((end[: 2 * n] - self.shift @ start[: 2 * n], opening, opening @ close))
        x = np.r_[np.linalg.solve(system[:, :-1], -system[:, -1]), 1.0]
        v0 = self.B[1] @ x[n : 2 * n]
        vd = self.B[1] @ (close @ x)[n : 2 * n]
        if not v0 < 0 < vd:
            raise ArithmeticError("wrong contact crossing direction")
        # Moving the closing event changes only the last equation (continuous acceleration).
        rhs = np.zeros(len(system))
        rhs[-1] = -KN * vd
        dx = np.linalg.solve(system[:, :-1], rhs)
        p = 1 / hypot(*x[-3:-1])
        dp = -(p**3) * (x[-3:-1] @ dx[-2:])
        z = p * x
        if samples:
            self._check(z, d, samples)
        return Orbit(d, p, atan2(-z[-2], z[-3]), dp, z[: 2 * n], max(abs(system @ z)))

    def _check(self, state, d, samples):
        """Replay both arcs and reject a detected extra crossing."""
        for a, dt, sign in ((self.outside, d, -1), (self.inside, pi - d, 1)):
            step = expm(a * (dt / samples))
            for j in range(samples):
                state = step @ state
                if j + 1 < samples:
                    plus, minus = state[-1] + KN * (self.B @ state[: self.n])
                    if plus <= 0 or sign * minus <= 0:
                        raise ArithmeticError("additional normal crossing")


class Ring:
    """八接头独立复核 / Orthonormal real ring with eight unilateral reactions."""

    def __init__(self, families, frequency):
        theta = np.arange(8) * pi / 4
        # Constant, alternating, three cosine and three sine shapes.
        R = np.column_stack(
            [np.ones(8), (-1.0) ** np.arange(8)]
            + [fn(k * theta) for fn in (np.cos, np.sin) for k in (1, 2, 3)]
        )
        R /= np.linalg.norm(R, axis=0)
        self.R = R
        bands = [families[i] for i in (0, 4, 1, 2, 3, 1, 2, 3)]
        self.B = np.hstack([np.outer(col, m.jump) for col, m in zip(R.T, bands)])
        self.load = np.sqrt(8) * np.concatenate([m.force for m in bands])
        lam = np.concatenate([m.lam for m in bands])
        self.n = len(lam)
        w = tau * frequency
        self.scale = 1e6 / w**2
        self.K = lam / w**2
        self.D = (ALPHA + BETA * lam) / w

    def flow(self, active, angle):
        """Exact linearized propagation for a specified subset of closed joints."""
        n = self.n
        B = self.B[active]
        K = np.diag(self.K) + KN * self.scale * B.T @ B
        A = np.block([[np.zeros((n, n)), np.eye(n)], [-K, -np.diag(self.D)]])
        return expm(A * angle)

    def direct(self, state, p, phase, samples=None, *, periods=1, rtol=2e-13, atol=1e-14):
        """Unscheduled nonlinear return. Optional phase samples for diagnostics."""

        def rhs(t, z):
            y, v = z[: self.n], z[self.n :]
            reaction = np.maximum(p + KN * (self.B @ y), 0) - p
            a = self.scale * (self.load * np.cos(phase + t) - self.B.T @ reaction)
            return np.concatenate((v, a - self.K * y - self.D * v))

        sol = solve_ivp(
            rhs,
            (0, periods * tau),
            state,
            t_eval=samples,
            method="DOP853",
            max_step=tau / 128,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.y[:, -1] if samples is None else sol.y


def verify_ring(families, frequency, orbit, step=1e-5):
    """Check all multipliers, then perturb the nonlinear ODE without an event timetable."""
    ring = Ring(families, frequency)
    even = np.arange(8) % 2 == 0
    both = ring.flow(slice(None), pi - orbit.d)
    M = both @ ring.flow(~even, orbit.d) @ both @ ring.flow(even, orbit.d)
    vals, vecs = np.linalg.eig(M)
    predicted = np.concatenate([Pair(families, frequency, r).spectrum(orbit.d) for r in range(4)])
    distance = abs(predicted[:, None] - vals)
    error = distance[linear_sum_assignment(distance)].max()

    def direct(z):
        return ring.direct(z, orbit.p, orbit.phase)

    state = np.zeros((2, ring.n))
    initial = orbit.state.reshape(2, -1)
    state[:, : initial.shape[1]] = np.sqrt(8) * initial
    z = state.ravel()
    i = np.argmax(abs(vals))
    if abs(vals[i].imag) > 1e-7:
        raise ValueError("directional gain check requires a real dominant multiplier")
    v = vecs[:, i].real
    v /= np.linalg.norm(v)
    response = (direct(z + step * v) - direct(z - step * v)) / (2 * step)
    return dict(
        spectrum_error=error,
        closure=max(abs(direct(z) - z)),
        multiplier=vals[i].real,
        perturbation=step,
        gain=v @ response,
        action_error=np.linalg.norm(response - M @ v),
    )


def radii(pairs, d):
    return {f"rho{g.r}{g.r + 4}": g.rho(d) for g in pairs}


def boundaries(families, f, intervals=40):
    """Locate sampled crossings, keeping order and direction rather than sorting by p."""
    pairs = [Pair(families, f, r) for r in range(3)]
    d = np.linspace(0.01, pi - 0.01, intervals + 1)
    for g in pairs:
        h = np.array([g.rho(t) - 1 for t in d])
        for i in np.flatnonzero(np.diff(h > 0)):
            root = brentq(lambda t: g.rho(t) - 1, d[i], d[i + 1])
            o = pairs[0].orbit(root)
            spectrum = g.spectrum(root)
            multiplier = spectrum[np.argmax(abs(spectrum))]
            yield dict(
                Hz=f,
                order=g.r,
                entering=h[i + 1] > 0,
                d_rad=root,
                p_N=o.p,
                dp_dd=o.dp_dd,
                real=multiplier.real,
                imag=multiplier.imag,
                **radii(pairs, root),
            )


def examples(families):
    """Three transverse growth tests, including the short-separation branch at 3240 Hz."""
    for f, p, low, high in ((3040, 0.135, 0.5, 2), (3140, 0.16, 0.6, 2.6), (3240, 0.30, 0.5, 1.65)):
        pairs = [Pair(families, f, r) for r in range(3)]
        base = pairs[0]
        o = base.at_preload(p, low, high)
        dominant = max(pairs, key=lambda g: g.rho(o.d))
        h = 1e-6
        lo, hi = [base.at_preload(p + s * h, low, high) for s in (-1, 1)]
        fd = (dominant.rho(hi.d) - dominant.rho(lo.d)) / (2 * h)
        yield dict(
            modes=len(families[0].lam),
            Hz=f,
            p_N=p,
            d_rad=o.d,
            dp_dd=o.dp_dd,
            **radii(pairs, o.d),
            order=dominant.r,
            drho_dp=dominant.sensitivity(o),
            fd_drho_dp=fd,
            **verify_ring(families, f, o),
        )


def main():
    from papers.output import COLORS, plot, save, table

    checks = []
    for count in (1, 8, 22):
        families = normal_modes(count)
        checks.extend(examples(families))
        print(
            count,
            "normal modes per order / max gain error",
            max(abs(c["gain"] - c["multiplier"]) for c in checks[-3:]),
            flush=True,
        )
    table(PAPER, "bloch_checks", checks)
    edges = [row for f in range(3000, 3421, 4) for row in boundaries(families, f)]
    table(PAPER, "bloch_boundaries", edges)
    fig, axes = plot(rows=2)
    angle, load = axes[0]
    for r, label in enumerate(("0 + 4", "1 + 5, 3 + 7", "2 + 6")):
        rows = [e for e in edges if e["order"] == r]
        for ax, key in ((angle, "d_rad"), (load, "p_N")):
            ax.scatter(
                [e["Hz"] for e in rows], [e[key] for e in rows], color=COLORS[r], s=9, label=label
            )
            ax.set_xlabel("Forcing frequency (Hz)")
    angle.set(title="Normal multiplier on the unit circle", ylabel="Separation angle d (rad)")
    angle.legend()
    load.set(title="Projection onto preload (can overlap)", ylabel="Preload (N)", yscale="log")
    slices = []
    for ax, f in zip(axes[1], (3140, 3240)):
        pairs = [Pair(families, f, r) for r in range(3)]
        for d in np.linspace(0.05, 3.10, 121):
            o = pairs[0].orbit(d)
            slices.append(dict(Hz=f, d_rad=d, p_N=o.p, **radii(pairs, d)))
        rows = [s for s in slices if s["Hz"] == f]
        for r in range(3):
            ax.plot(
                [s["d_rad"] for s in rows], [s[f"rho{r}{r + 4}"] for s in rows], color=COLORS[r]
            )
        ax.axhline(1, color="grey", ls="--", lw=1)
        ax.set(title=f"{f} Hz", xlabel="Separation angle d (rad)", ylabel="Normal spectral radius")
    table(PAPER, "bloch_slices", slices)
    save(PAPER, "bloch", fig)


if __name__ == "__main__":
    main()
