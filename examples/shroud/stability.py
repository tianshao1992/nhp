"""EO4 两模态周期打靶 / Independent time-domain check restricted to the EO4 subspace.

The two joint motions are ±(x,y), in µm. The normal equation is independent
of x. Thus the monodromy is block triangular, with a 2×2 normal
block and a 4×4 tangential block containing both independent Jenkins histories.
Only the diagonal blocks are needed for *all six* multipliers, not mode shapes.
This experiment selects positive preload and one separation per joint per period.
"""

from dataclasses import dataclass
from math import atan2, cos, exp, hypot, pi, sin, sqrt, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq

# H8 open-interface modes, area-weighted jumps, prescribed loads and material law.
FT, FN = 2696.62371606, 2989.7158079
BT, BN = 18.9840632, 22.1331956
MT, MN = 1e-6 / BT**2, 1e-6 / BN**2
PT, PN = 9.49203160 / BT, 0.4 * 7.83139550 / BN
ZETA, KT, KN, MU = 0.003, 0.10, 0.22, 0.3


def _transition(k, z, t):
    """齐次传递 / (u, u') for u'' + 2z u' + k u = 0, prime denotes phase."""
    w = sqrt(k - z * z)
    c, s = cos(w * t), sin(w * t) / w
    return exp(-z * t) * np.array([[c + z * s, s], [-k * s, c - z * s]])


def _normal_constants(f):
    m = MN * (tau * f) ** 2
    k = (FN / f) ** 2
    return m, ZETA * FN / f, k + KN / (2 * m), k + KN / m


def half_flow(f, d):
    """接触力在开闭时连续 / No velocity reset or saltation jump at lift-off."""
    _, z, outside, inside = _normal_constants(f)
    return _transition(inside, z, pi - d) @ _transition(outside, z, d)


@dataclass
class Orbit:
    f: float
    d: float
    p: float
    phase: float
    velocity: float
    normal_error: float
    dp_dd: float

    def normal(self, theta):
        """第一半周的法向轨道 / Free one joint over 0 < θ < d, then close both."""
        m, z, outside, inside = _normal_constants(self.f)

        def segment(k, start, u, v, t, bias):
            c = PN * np.exp(1j * (self.phase + start)) / (m * complex(k - 1, 2 * z))
            w = sqrt(k - z * z)
            a = u - bias / k - c.real
            b = (v + c.imag + z * a) / w
            decay = np.exp(-z * t)
            co, si = np.cos(w * t), np.sin(w * t)
            y = decay * (a * co + b * si)
            dy = decay * w * (b * co - a * si) - z * y
            harmonic = c * np.exp(1j * t)
            return np.array([y + harmonic.real + bias / k, dy - harmonic.imag])

        gap = self.p / KN
        exterior = segment(outside, 0, gap, self.velocity, theta, -self.p / (2 * m))
        turn = segment(outside, 0, gap, self.velocity, self.d, -self.p / (2 * m))
        interior = segment(inside, self.d, *turn, theta - self.d, 0)
        return np.where(theta <= self.d, exterior, interior)

    @property
    def normal_map(self):
        half = half_flow(self.f, self.d)
        return half @ half


def orbit(f, d):
    """以分离角延拓 / Use d instead of f or p to pass a fold without branch jumps.

    y(0)=g, y(d)=g, (y,y')(π)=−(g,y'(0)), g=p/kn. Scale y by g and solve
    the three linear conditions for y'(0)/g, Pn cos(φ)/g and −Pn sin(φ)/g.
    """
    if not (0 < f < np.inf and 0 < d < pi):
        raise ValueError("positive frequency and 0 < separation phase < π required")
    m, z, a, b = _normal_constants(f)

    def particular(k, t, bias=0):
        c = complex(cos(t), sin(t)) / (m * complex(k - 1, 2 * z))
        return np.array([[bias / (m * k), 0, c.real, c.imag], [0, 0, -c.imag, c.real]])

    y0 = np.eye(2, 4)
    y1 = particular(a, d, -KN / 2) + _transition(a, z, d) @ (y0 - particular(a, 0, -KN / 2))
    y2 = particular(b, pi) + _transition(b, z, pi - d) @ (y1 - particular(b, d))
    equations = np.vstack([y1[0] - y0[0], y2 + y0])
    v, fc, fs = np.linalg.solve(equations[:, 1:], -equations[:, 0])
    gap = PN / hypot(fc, fs)
    crossing_speed = y1[1] @ [1, v, fc, fs]
    if v <= 0 or crossing_speed >= 0:
        raise ArithmeticError("wrong separation direction")
    defect = np.max(abs(equations @ [gap, gap * v, gap * fc, gap * fs]))
    # 法向连接处加速度连续 / Moving the crossing changes the first row by y'(d).
    # In the final two equations, the states propagated from either side cancel.
    _, dfc, dfs = np.linalg.solve(equations[:, 1:], [-crossing_speed, 0, 0])
    p = KN * gap
    dp = -p * (fc * dfc + fs * dfs) / (fc**2 + fs**2)
    return Orbit(f, d, p, atan2(-fs, fc), gap * v, defect, dp)


def _tangent_step(f, h):
    """一步解析卷积 / Linear interpolation of the two tractions over each time step.

    (x,v)₁ = A (x,v)₀ + Δx_forcing + c₀ ΣT₀ + c₁ ΣT₁.
    The oscillator and cosine forcing are integrated exactly.
    """
    k, z, m = (FT / f) ** 2, ZETA * FT / f, MT * (tau * f) ** 2
    a = _transition(k, z, h)
    flow = expm(h * np.array([[0, 1, 0, 0], [-k, -2 * z, -0.5 / m, 0], [0, 0, 0, 1], [0, 0, 0, 0]]))
    c1 = flow[:2, 3] / h
    c0 = flow[:2, 2] - c1
    # 固定法向轨道下的四种切线 / dT₁ = stick * [dT₀ + kt (dx₁−dx₀)].
    base = np.column_stack((a, c0, c0))
    steps = []
    for i in range(4):
        stick = np.array([[i & 1], [i >> 1]])
        linear = stick * np.array([[-KT, 0, 1, 0], [-KT, 0, 0, 1]])
        slope = KT * stick.sum()
        load = (linear.sum(axis=0) + slope * base[0]) / (1 - slope * c1[0])
        mechanical = base + c1[:, None] * load
        steps.append(np.vstack((mechanical, linear + KT * stick * mechanical[0])))
    return a, c0, c1, steps


class Cycle:
    """用相反接头的独立记忆打靶 / State (x,x',T(x),−T(−x)), traction in N."""

    def __init__(self, o, n):
        if n < 16:
            raise ValueError("at least 16 steps per half cycle required")
        self.orbit = o
        theta = np.linspace(0, pi, n + 1)
        y = o.normal(theta)[0]
        outside = theta < o.d
        if np.any(abs(y[~outside]) > o.p / KN + 1e-9) or np.any(y[outside] < o.p / KN - 1e-9):
            raise ArithmeticError("additional normal crossing")
        y[0], y[-1] = o.p / KN, -o.p / KN
        self.theta, self.y = theta, y
        limits = MU * np.maximum(o.p + KN * y[:, None] * [1, -1], 0)
        a, c0, c1, self.steps = _tangent_step(o.f, pi / n)
        self.coefficients = (*a.ravel(), *c0, *c1)
        m = MT * (tau * o.f) ** 2
        z = (
            PT
            * np.exp(1j * (o.phase + theta))
            / (m * complex((FT / o.f) ** 2 - 1, 2 * ZETA * FT / o.f))
        )
        harmonic = np.column_stack((z.real, -z.imag))
        self.seed = np.r_[harmonic[0], 0, 0]
        increment = harmonic[1:] - harmonic[:-1] @ a.T
        self.inputs = np.column_stack((increment, limits[1:])).tolist()

    def half(self, state):
        """Implicit return map T± ← clip(T± + kt Δx, ±μN±) and its exact discrete tangent."""
        x, v, tp, tm = map(float, state)
        a, b, c, d, x0, v0, x1, v1 = map(float, self.coefficients)
        jac = np.eye(4)
        history = [(x, v, tp, tm)]
        for fx, fv, lp, lm in self.inputs:
            free = a * x + b * v + fx + x0 * (tp + tm)
            speed = c * x + d * v + fv + v0 * (tp + tm)
            dx = free - x
            for _ in range(5):
                u, w = tp + KT * dx, tm + KT * dx
                plus, minus = abs(u) < lp, abs(w) < lm
                p, q = min(lp, max(-lp, u)), min(lm, max(-lm, w))
                error = dx - (free - x + x1 * (p + q))
                if abs(error) < 2e-15:
                    break
                dx -= error / (1 - x1 * KT * (plus + minus))
            else:
                raise ArithmeticError("local friction return did not converge")
            x, v, tp, tm = x + dx, speed + v1 * (p + q), p, q
            jac = self.steps[plus + 2 * minus] @ jac
            history.append((x, v, tp, tm))
        # 半周后交换接头 / Sign reversal and exchange convert the next half to the same map.
        return -np.array([x, v, tm, tp]), -jac[[0, 1, 3, 2]], np.array(history)

    def solve(self, seed=None):
        """Newton correction of the half-period fixed point, then replay both halves."""
        state = self.seed if seed is None else seed
        for _ in range(20):
            end, jac, first = self.half(state)
            if max(abs(end - state)) < 1e-11:
                break
            state = state + np.linalg.solve(np.eye(4) - jac, end - state)
        else:
            raise ArithmeticError("tangential shooting failed")
        final, second_jac, second = self.half(end)
        closure = max(abs(final - state))
        if closure > 1e-9:
            raise ArithmeticError("unclosed Jenkins history")
        self.state, self.tangent_map, self.closure = state, second_jac @ jac, closure
        self.history = np.vstack([first[:-1], -second[:-1, [0, 1, 3, 2]]])
        self.multipliers = np.r_[
            np.linalg.eigvals(self.orbit.normal_map), np.linalg.eigvals(self.tangent_map)
        ]
        return self


def _trace_derivative(f, d):
    """∂ tr H/∂d, H = B(π−d) A(d). Only the (2,1) stiffness entry changes."""
    _, z, a, b = _normal_constants(f)
    return (b - a) * (_transition(a, z, d) @ _transition(b, z, pi - d))[0, 1]


def sensitivity(c):
    """固定频率，分支内的主乘子模灵敏度 / dρ/dp on one regular branch."""
    o = c.orbit
    if abs(o.dp_dd) < 1e-8:
        raise ValueError("preload is singular at a fold")
    if max(abs(c.multipliers[:2])) <= max(abs(c.multipliers[2:])) + 1e-6:
        raise ValueError("the normal block is not strictly dominant")
    half = half_flow(o.f, o.d)
    roots = np.linalg.eigvals(half)
    if abs(roots[0] - roots[1]) < 1e-7:
        raise ValueError("multiple half-period multiplier")
    if np.iscomplexobj(roots):
        return 0.0  # ρ = det(H) = exp(−2πζ FN/f) is independent of d.
    # ν² − tr(H) ν + det(H) = 0, ρ = ν², det(H) independent of d.
    nu = roots[np.argmax(abs(roots))]
    return 2 * nu**2 * _trace_derivative(o.f, o.d) / ((2 * nu - np.trace(half)) * o.dp_dd)


def _det(f, d):
    return np.linalg.det(np.eye(2) + half_flow(f, d))


def _minimum(f):
    return brentq(lambda d: _trace_derivative(f, d), 0, pi)


def folds(f):
    """Track both roots of det(I+H)=0 in the normal transition band."""
    if not 3210 <= f <= 3415:
        raise ValueError("use the 3210..3415 Hz normal transition band")
    middle = _minimum(f)
    if _det(f, middle) >= 0:
        return ()
    return tuple(
        orbit(f, brentq(lambda d: _det(f, d), a, b)) for a, b in ((0, middle), (middle, pi))
    )


def at_preload(f, p, low, high):
    """选择同一光滑分支 / Specify a separation-angle bracket, not an amplitude guess."""
    return orbit(f, brentq(lambda d: orbit(f, d).p - p, low, high, xtol=1e-13))


def _direct(o, state):
    """Independent nonlinear normal return, without imposing any event times."""
    m = MN * (tau * o.f) ** 2

    def rhs(t, q):
        y, v = q
        reaction = 0.5 * (max(o.p + KN * y, 0) - max(o.p - KN * y, 0))
        acceleration = (PN * cos(o.phase + t) - reaction) / m
        return v, acceleration - 2 * ZETA * FN / o.f * v - (FN / o.f) ** 2 * y

    sol = solve_ivp(
        rhs, (0, tau), state, method="DOP853", max_step=tau / 96, atol=1e-13, rtol=2e-13
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.y[:, -1]


def verify(c):
    """Compare both monodromy blocks against independent perturbations of each state."""
    o = c.orbit
    initial = np.array([o.p / KN, o.velocity])

    def tangent(z):
        return c.half(c.half(z)[0])[0]

    def error(flow, x, target, eps):
        directions = eps * np.eye(len(x))
        fd = np.column_stack([(flow(x + u) - flow(x - u)) / (2 * eps) for u in directions])
        return np.max(abs(fd - target))

    return dict(
        direct_normal_closure=max(abs(_direct(o, initial) - initial)),
        normal_map_error=error(lambda q: _direct(o, q), initial, o.normal_map, 1e-4),
        tangent_map_error=error(tangent, c.state, c.tangent_map, 1e-6),
    )


def record(c):
    """Report all multipliers, preserving multiplicity, and the common HB observables."""
    o = c.orbit
    x = c.history[:, 0]
    y = np.r_[c.y[:-1], -c.y[:-1]]
    w = np.fft.rfft(np.array([x, y]))[:, 1] * (2 / len(x)) * np.exp(-1j * o.phase)
    data = dict(
        frequency_Hz=o.f,
        preload_N=o.p,
        separation_rad=o.d,
        phase_rad=o.phase,
        steps=len(x),
        x_peak_um=max(abs(x)),
        y_peak_um=max(abs(y)),
        x1_um=abs(w[0]),
        y1_um=abs(w[1]),
        x_cos=w[0].real,
        x_sin=-w[0].imag,
        y_cos=w[1].real,
        y_sin=-w[1].imag,
        rho=max(abs(c.multipliers)),
        rho_normal=max(abs(c.multipliers[:2])),
        rho_tangent=max(abs(c.multipliers[2:])),
        normal_closure=o.normal_error,
        tangent_closure=c.closure,
    )
    for i, val in enumerate(c.multipliers, 1):
        data[f"lambda{i}_real"] = val.real
        data[f"lambda{i}_imag"] = val.imag
    return data


def _verification():
    checks, refinement = [], []
    for f, p, low, high in (
        (2800, 0.05, 0.1, 3.1),
        (3240, 0.31, 0.1, 1.5),
        (3240, 0.31, 1.5, 2.5),
        (3240, 0.31, 2.9, 3.1),
    ):
        o = at_preload(f, p, low, high)
        for n in (256, 512, 1024, 2048, 4096, 8192):
            c = Cycle(o, n).solve()
            refinement.append(record(c))
        checks.append(record(c) | verify(c))
    return checks, refinement


def _stability():
    # At fixed preload, separate the branches by the two stationary values of p(d).
    rows = []
    p = 0.31
    lower = brentq(lambda f: folds(f)[1].p - p, 3215, 3225)
    upper = brentq(lambda f: folds(f)[0].p - p, 3240, 3250)
    for f in np.unique(np.r_[np.linspace(lower, upper, 96), np.arange(3220, 3251, 1)]):
        first, last = folds(f)
        nodes = [orbit(f, 1e-5), first, last, orbit(f, pi - 1e-5)]
        for branch, (a, b) in enumerate(zip(nodes, nodes[1:])):
            if abs(a.p - p) < 1e-11:
                o = a
            elif abs(b.p - p) < 1e-11:
                o = b
            elif (a.p - p) * (b.p - p) < 0:
                o = at_preload(f, p, a.d, b.d)
            else:
                continue
            rows.append(dict(sweep="frequency", branch=branch) | record(Cycle(o, 512).solve()))
    first, last = folds(3240)
    for branch, (a, b) in enumerate(((0.01, first.d), (first.d, last.d), (last.d, pi - 0.01))):
        for d in np.linspace(a, b, 90):
            c = Cycle(orbit(3240, d), 512).solve()
            rows.append(dict(sweep="preload", branch=branch) | record(c))
    return rows


def _sensitivity():
    first, last = folds(3240)
    rows = []
    for d in np.linspace(first.d + 0.045, last.d - 0.008, 60):
        o = orbit(3240, d)
        c = Cycle(o, 512).solve()

        def radius(p):
            shifted = at_preload(o.f, p, first.d, last.d)
            return max(abs(Cycle(shifted, 512).solve().multipliers))

        step = 5e-7
        slope = sensitivity(c)
        # Offset the truncation error near the fold with a fourth-order central check.
        near = radius(o.p + step) - radius(o.p - step)
        far = radius(o.p + 2 * step) - radius(o.p - 2 * step)
        fd = (8 * near - far) / (12 * step)
        rows.append(
            record(c)
            | dict(
                drho_dp=slope, central_difference=fd, step_N=step, absolute_error=abs(fd - slope)
            )
        )
    return rows


def _boundary():
    def cusp(a, b):
        f = brentq(lambda f: _det(f, _minimum(f)), a, b)
        return orbit(f, _minimum(f))

    bottom, top = cusp(3210, 3215), cusp(3410, 3415)
    rows = []

    def check(o, branch):
        c = Cycle(o, 512).solve()
        if max(abs(c.multipliers[2:])) >= 1 or min(abs(c.multipliers - 1)) > 1e-8:
            raise ArithmeticError("a different instability precedes this fold")
        rows.append(dict(branch=branch, dp_dd=o.dp_dd, det_I_plus_H=_det(o.f, o.d)) | record(c))

    check(bottom, "meeting")
    for f in np.arange(3213, 3414, 2):
        a, b = folds(f)
        check(a, "lower")
        check(b, "upper")
    check(top, "meeting")
    return rows


def main():
    from .output import COLORS, plot, save, table

    def values(data, name):
        return np.array([row[name] for row in data])

    year16 = "2016_periodic_stability"
    year17 = "2017_stability_sensitivity"
    year18 = "2018_instability_boundary"
    checks, refinement = _verification()
    table(year16, "verification", checks)
    table(year16, "convergence", refinement)
    rows = _stability()
    table(year16, "stability", rows)
    fig, (response, radius, pressure) = plot(cols=3, width=13.5)
    fig.suptitle(
        "EO4   /   Periodic orbits with alternating shroud separation   ·   two-mode subspace"
    )
    for branch, label in enumerate(("Small", "Intermediate", "Large")):
        frequency = [r for r in rows if r["branch"] == branch and r["sweep"] == "frequency"]
        preload = [r for r in rows if r["branch"] == branch and r["sweep"] == "preload"]
        hz = values(frequency, "frequency_Hz")
        style = dict(color=COLORS[branch], label=label, lw=2)
        # The stable radii coincide while both normal pairs are complex conjugates.
        if branch == 0:
            style.update(marker="o", ms=4, mfc="white", markevery=10, zorder=4)
        response.plot(hz, values(frequency, "y1_um"), **style)
        radius.plot(hz, values(frequency, "rho"), **style)
        pressure.plot(values(preload, "preload_N"), values(preload, "rho"), **style)
    response.legend(frameon=False)
    response.set(
        xlabel="Frequency (Hz)", ylabel="Normal first harmonic (µm)", title="Preload 0.31 N"
    )
    for ax in (radius, pressure):
        ax.axhline(1, color="#555555", ls="--", lw=1)
        ax.set_ylabel("Largest multiplier modulus")
    radius.set(xlabel="Frequency (Hz)", title="Preload 0.31 N")
    pressure.set(xlabel="Preload (N)", title="Frequency 3240 Hz")
    save(year16, "stability", fig)

    rows = _sensitivity()
    table(year17, "sensitivity", rows)
    fig, (left, right) = plot()
    fig.suptitle("EO4   /   Intermediate branch at 3240 Hz   ·   two-mode subspace")
    d = values(rows, "separation_rad")
    left.plot(d, values(rows, "rho"), lw=2)
    left.set(xlabel="Separation per joint (rad)", ylabel="Largest multiplier modulus")
    right.plot(d, values(rows, "drho_dp"), label="Moving event derivative", lw=2)
    right.plot(
        d[::3],
        values(rows, "central_difference")[::3],
        "o",
        mfc="none",
        label="Re-solved central difference",
    )
    right.set_yscale("symlog", linthresh=0.3)
    right.set(xlabel="Separation per joint (rad)", ylabel="Preload sensitivity of ρ (1/N)")
    right.legend(frameon=False)
    save(year17, "sensitivity", fig)

    rows = _boundary()
    table(year18, "boundary", rows)
    fig, (left, right) = plot()
    fig.suptitle("EO4   /   Folds of alternating separation orbits   ·   two-mode subspace")
    for ax in (left, right):
        for branch in ("lower", "upper"):
            group = [r for r in rows if r["branch"] in (branch, "meeting")]
            ax.plot(
                values(group, "frequency_Hz"),
                values(group, "preload_N"),
                lw=2,
                label=f"{branch.title()} fold",
            )
        ax.set(xlabel="Frequency (Hz)", ylabel="Preload (N)")
    left.legend(frameon=False)
    right.set(xlim=(3210, 3250), ylim=(0.20, 0.85))
    right.scatter([3240], [0.31], s=40, color=COLORS[2], zorder=5, label="Three solutions checked")
    right.legend(frameon=False)
    save(year18, "boundary", fig)


if __name__ == "__main__":
    main()
