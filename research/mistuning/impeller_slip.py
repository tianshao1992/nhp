"""A local section at the first negative slip after elastic re-entry.

TD-13 research diagnostic. The added harmonic is unforced. The normal
preload is zero, kt=1 N/µm and mu=0.3. Gains between zero and one are
auxiliary continuation parameters, not physical control variables.
"""

from dataclasses import dataclass
from math import factorial, remainder, tau
from numbers import Integral

import numpy as np
from scipy.optimize import brentq

from nhp.analysis.contact_cycle import _inspect
from nhp.harmonic.receptance import _pairs
from research.mistuning.impeller_arc import _linear
from research.mistuning.impeller_order_arc import GainArc, GainPoint


def _wave(q, phase, order=0):
    h = np.arange(len(q))
    return ((1j * h) ** order * np.exp(1j * h * phase) @ q).real


def _positive(q, bounds, order):
    """Taylor lower estimate on a short interval, including a Fourier tail bound.

    The remainder uses the global sixth higher derivative of the finite
    series. This is a numerical screen, not a directed-rounding certificate.
    """
    left, right = bounds
    mid, width = (left + right) / 2, (right - left) / 2
    value = _wave(q, mid, order)
    for k in range(1, 6):
        value -= abs(_wave(q, mid, order + k)) * width**k / factorial(k)
    h = np.arange(len(q), dtype=float)
    value -= np.sum(abs(q) * h ** (order + 6)) * width**6 / factorial(6)
    return value > 0


@dataclass(frozen=True)
class Margin:
    """Local unconstrained traction margin in N and its motion derivative."""

    value: float
    entry: float
    minimum: float
    curvature: float
    width: float
    gradient: np.ndarray


@dataclass(frozen=True)
class SlipWindow:
    """Two fixed phase windows (rad) on the same unwrapped contact interval.

    The first must isolate a transverse entry into sticking. The second must
    bracket a strictly convex minimum of x(t)-x(entry)+0.3*ky*y(t) while
    closed. No intervening event is allowed. Failure requires a new window
    or a different continuation parameter.
    """

    entry: tuple[float, float]
    minimum: tuple[float, float]

    def __post_init__(self):
        a, b = self.entry
        c, d = self.minimum
        if not all(np.isfinite([a, b, c, d])) or not a < b < c < d < a + tau:
            raise ValueError("Expected ordered phase windows within a single period")

    def _geometry(self, q, ky):
        normal = q[:, 1]
        test = q[:, 0] + (0.3 * ky) * normal
        if not (
            _positive(normal, self.entry, 1)
            and _positive(normal, self.minimum, 0)
            and _positive(test, self.minimum, 2)
        ):
            raise ArithmeticError("Cannot isolate a transverse entry and a closed convex minimum")
        a, b = self.entry
        c, d = self.minimum
        if not (
            _wave(normal, a) < 0 < _wave(normal, b) and _wave(test, c, 1) < 0 < _wave(test, d, 1)
        ):
            raise ArithmeticError("Entry or minimum outside the requested window")
        e = brentq(lambda t: _wave(normal, t), a, b, xtol=1e-14)
        t = brentq(lambda u: _wave(test, u, 1), c, d, xtol=1e-14)
        origin = _wave(q[:, 0], e)

        def gap(u):
            x, y = _wave(q, u)
            return (x - origin) + (0.3 * ky) * y

        if min(gap(c), gap(d)) <= 0:
            raise ArithmeticError("Slip extends outside the minimum window")
        m = gap(t)
        width = t - brentq(gap, c, t, xtol=1e-14) if m < 0 else 0.0

        def basis(u):
            h = np.arange(len(q))
            return np.column_stack([np.cos(h * u), np.sin(h * u)]).ravel()

        # At the minimum the phase term vanishes. At re-entry it does not:
        # dy(e) + y'(e) de = 0, so -x'(e) de = x'(e) dy(e) / y'(e).
        dx, dy = _wave(q, e, 1)
        gradient = np.zeros(4 * len(q))
        gradient[::2] = basis(t) - basis(e)
        gradient[1::2] = 0.3 * ky * basis(t) + (dx / dy) * basis(e)
        gradient.flags.writeable = False
        return Margin(float(m), e, t, float(_wave(test, t, 2)), width, gradient)

    def measure(self, q, ky):
        """Check the predicted excursion against the independently located events."""
        from nhp.forces import Friction

        q = np.asarray(q, dtype=complex)
        if (
            q.ndim != 2
            or q.shape[1] != 2
            or len(q) < 2
            or not np.isfinite(q).all()
            or q[0].imag.any()
            or not 0 < ky < np.inf
        ):
            raise ValueError("Check the two-axis phasors, real DC and normal stiffness")
        m = self._geometry(q, ky)
        law = Friction((0, 1), 1.0, ky, 0.0, 0.3, integration="event")
        _, events = _inspect(law, q, matrix_free=True)
        a, b = self.entry
        lifted = sorted((a + (t - a) % tau, mode) for mode, t in events)
        if (
            not lifted
            or lifted[-1][1] != "open"
            or lifted[0][1] != "elastic"
            or lifted[0][0] >= b
            or abs(remainder(lifted[0][0] - m.entry, tau)) > 1e-8
        ):
            raise ArithmeticError("Expected open-to-stick re-entry")
        local = [(t, mode) for t, mode in lifted[1:] if t <= self.minimum[1]]
        if m.value < 0:
            if (
                [mode for _, mode in local] != ["negative", "elastic"]
                or abs(local[1][0] - m.minimum) > 1e-8
                or abs((local[1][0] - local[0][0]) - m.width) > 1e-3 * m.width
            ):
                raise ArithmeticError("Inconsistent negative slip timing")
        elif local:
            raise ArithmeticError("Intervening event on the sticking interval")
        return m


def slip_section(
    arc: GainArc, point: GainPoint, window: SlipWindow, target, *, radius, atol=1e-9, maxiter=15
):
    """Correct in (reaction, scaled gain) at a signed local margin in N.

    Explicitly exclude zero and targets inside the tolerance band. The
    caller supplies a radius in the combined motion and scaled-gain norm,
    in µm. Both the port and the recovered motion must pass the section.
    This checks local equilibria, not a connection across exact grazing.
    """
    arc._check(point)
    if (
        arc.link.preload != 0
        or not 0 < radius < np.inf
        or not 0 < atol < abs(target) < np.inf
        or not isinstance(maxiter, Integral)
        or isinstance(maxiter, bool)
        or maxiter < 1
    ):
        raise ValueError("Check zero preload, nonzero target, tolerance, radius and budget")
    ky = arc.link.ky
    q, r, _ = point.equilibrium.solution
    window.measure(q, ky)
    s = arc.scale * point.gain
    origin = np.r_[_pairs(q), s]
    force = _pairs(r)
    for _ in range(maxiter):
        local, eq = arc._state(s)
        x = eq.free - (eq.blocks @ force.reshape(-1, 4, 1)).ravel()
        x[2:4] = 0.0
        if not np.linalg.norm(np.r_[x, s] - origin) <= radius:
            raise ArithmeticError("Slip section left the prescribed neighborhood")
        motion = eq.phasor(x)
        trial = window._geometry(motion, ky)
        gap = trial.value - target
        residual = force - eq.reaction(x)
        if (
            abs(gap) <= atol
            and np.max(abs(eq.phasor(residual))) <= 1e-8
            and np.max(abs(eq.phasor(eq.residual(x)))) <= 1e-9
        ):
            sol = local.ports._recover(motion, eq.phasor(force))
            result = local.start(ky, sol)
            restored = 1e6 * (sol[2] @ local.ports.p.T)
            for state in (motion, restored):
                metric = window.measure(state, ky)
                if abs(metric.value - target) > atol:
                    raise ArithmeticError("Recovered motion missed the slip section")
            return arc._accept(s / arc.scale, result, eq, point.direction)

        normal = np.r_[trial.gradient, 0.0]
        jac, row = arc._force_system(eq, x, force, normal)
        step = _linear(jac, row, np.r_[residual, gap])
        force -= step[:-1]
        s -= step[-1]
    raise ArithmeticError("Slip section iteration limit")
