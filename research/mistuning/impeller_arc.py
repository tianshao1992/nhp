"""Opt-in TD-13 stiffness continuation on an already identified contact branch.

The default monotone `impeller_stiffness.path` is independent.  Hold preload,
compliance, frequency and order fixed.  State = [real Fourier slots in µm,
scale * ln(k / k_ref)].  Use dense bordered systems in the small port space.
"""

from dataclasses import dataclass, field
from math import exp, log

import numpy as np

from nhp.forces import Friction
from nhp.harmonic.receptance import _inputs, _pairs, _PortEquation
from research.mistuning import impeller_joint as joint

_MOTION = 1e-9  # µm
_FORCE = 1e-8  # N
_SECTION = 1e-11  # µm


class SectionJump(ArithmeticError):
    """The fixed-parameter correction could not be located on the local arc."""


@dataclass(frozen=True, eq=False)
class ArcPoint:
    """An accepted point, with tangent in the scaled motion coordinates."""

    ky: float
    solution: tuple
    tangent: np.ndarray
    motion_error: float
    force_error: float
    _owner: object = field(repr=False)
    _parent: object = field(repr=False)
    _stamp: object = field(default_factory=object, repr=False)


def _linear(jac, normal, rhs):
    try:
        delta = np.linalg.solve(np.vstack([jac, normal]), rhs)
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("Singular bordered tangent") from exc
    if not np.isfinite(delta).all():
        raise ArithmeticError("Nonfinite bordered correction")
    delta[2:4] = 0.0  # The two sin(0) slots are not physical variables.
    return delta


def _normal(x):
    # Each order stores [a_t, a_n, b_t, b_n], complex phasor a - i b.
    normal = x.copy()
    normal[::2] = 0.0
    return normal


class StiffnessArc:
    """One event-integrated (t, n) port with kt=1 N/µm and mu=0.3.

    Use an already balanced solution, e.g. Ports.polish after Ports.solve.
    Choose scale in µm to balance motion and log-stiffness changes.  A failed
    advance raises, so that callers can retain the rejection and reduce ds.
    Keep the supplied Ports and the arc parameters unchanged during tracing.
    """

    def __init__(self, ports, order, preload, *, scale):
        if (
            type(order) is not int
            or not 1 <= order < len(ports.free)
            or not 0 <= preload < np.inf
            or not 0 < scale < np.inf
        ):
            raise ValueError("Check prepared order, nonnegative preload and positive scale")
        self.ports, self.order, self.preload, self.scale = ports, order, preload, scale
        self._owner = object()
        self.config = joint.configuration(order, "analytic")
        stop = order + 1
        self.G, self.g = _inputs(
            1e6 * (ports.p @ ports.flex[:stop]),
            1e6 * (ports.free[:stop] @ ports.p.T),
            self._law(1.0),
            self.config,
        )
        if self.g.shape[1] != 2:
            raise ValueError("Expected one tangential and one normal coordinate")

    def _law(self, ky):
        return Friction((0, 1), 1.0, ky, self.preload, 0.3, integration="event")

    def _equation(self, ky):
        if not 0 < ky < np.inf:
            raise ArithmeticError("Stiffness outside representable domain")
        return _PortEquation(self.G, self.g, self._law(ky), self.config, True, None)

    def _motion_jac(self, eq, x):
        jac = eq.jacobian(x)
        # At fixed motion, dF/dln(k) = D F @ x_normal for this specific law.
        n = _normal(x)
        return np.column_stack([jac, (jac @ n - n) / self.scale])

    def _force_jac(self, eq, x):
        jac = eq.jacobian(x, right=True)
        jac[:, 2:4] = 0.0
        jac[2, 2] = jac[3, 3] = 1.0
        derivative = eq.aft.get_jacobian().detach().numpy().reshape(x.size, x.size)
        return np.column_stack([jac, -(derivative @ _normal(x)) / self.scale])

    def _accept(self, ky, solution, normal, parent=None):
        eq = self._equation(ky)
        q, r, y = (np.array(a, dtype=complex, copy=True) for a in solution)
        if (
            q.shape != self.g.shape
            or r.shape != self.g.shape
            or y.shape != self.ports.free[: len(q)].shape
            or any(not np.isfinite(v).all() or v[0].imag.any() for v in (q, r, y))
        ):
            raise ValueError("Expected finite port and physical coefficients with real DC")
        recovered = self.ports._recover(q, r)[2]
        actual = 1e6 * (recovered @ self.ports.p.T)
        if np.max(abs(y - recovered)) * 1e6 > _MOTION or np.max(abs(q - actual)) > _MOTION:
            raise ArithmeticError("Inconsistent recovered motion")
        joint.check_history(self._law(ky), q, actual)
        motion, force = [], []
        for v in (q, actual):
            x = _pairs(v)
            motion.append(np.max(abs(eq.phasor(eq.residual(x)))))
            force.append(np.max(abs(r - eq.phasor(eq.reaction(x)))))
        if not (np.max(motion) <= _MOTION and np.max(force) <= _FORCE):
            raise ArithmeticError("Unbalanced motion or contact reaction")
        jac = self._motion_jac(eq, _pairs(q))
        tangent = _linear(jac, normal, np.r_[np.zeros(len(jac)), 1.0])
        norm = np.linalg.norm(tangent)
        if not 0 < norm < np.inf:
            raise ArithmeticError("Undefined tangent")
        tangent /= norm
        for v in q, r, y, tangent:
            v.flags.writeable = False
        return ArcPoint(ky, (q, r, y), tangent, max(motion), max(force), self._owner, parent)

    def start(self, ky, solution, *, sign=1):
        """Initialize away from a turn. sign chooses increasing or decreasing k."""
        if not 0 < ky < np.inf or sign not in (-1, 1):
            raise ValueError("Expected positive finite stiffness and sign ±1")
        return self._accept(ky, solution, np.r_[np.zeros(2 * self.g.size), sign])

    def replay(self, source, ky, solution, *, sign=1):
        """Recheck an old root, then correct its reaction on rebuilt linear fields.

        Both arcs must represent the same physical model. The operator check
        catches gross mismatches but cannot authenticate mesh or load provenance.
        This is not a step in stiffness, preload or truncation order.
        """
        a, b = source.ports, self.ports
        if (
            source.order != self.order
            or source.preload != self.preload
            or a.hz != b.hz
            or not np.array_equal(a.mass, b.mass)
            or not np.array_equal(a.p, b.p)
        ):
            raise ValueError("Replay requires the same order, preload and port configuration")
        for previous, current in ((source.G, self.G), (source.g, self.g)):
            if not np.max(abs(previous - current)) <= 1e-8 * np.max(abs(previous)):
                raise ValueError("Rebuilt port operator or free response changed")
        # polish only needs q and r. Reject inconsistent old physical probes too.
        checked = source.start(ky, solution)
        updated = self.ports.polish(self._law(ky), checked.solution)
        result = self.start(ky, updated, sign=sign)
        if not np.max(abs(result.solution[2] - checked.solution[2])) <= 1e-13:
            raise ArithmeticError("Replayed physical probes left the local neighborhood")
        return result

    def _check(self, point):
        if point._owner is not self._owner:
            raise ValueError("Point from a different continuation")

    def _motion(self, base, seed, normal):
        z = seed.copy()
        for _ in range(15):
            eq = self._equation(base * exp(z[-1] / self.scale))
            x = z[:-1]
            residual = eq.residual(x)
            gap = normal @ (z - seed)
            delta = _linear(self._motion_jac(eq, x), normal, np.r_[residual, gap])
            if max(np.max(abs(residual)), np.max(abs(delta))) < _MOTION and abs(gap) < _SECTION:
                return eq.phasor(x), np.r_[eq.reaction(x), z[-1]]
            z -= delta
        raise ArithmeticError("Motion correction limit")

    def _reaction(self, base, seed, normal, state):
        # Keep r as a separate unknown.  In the force system the section row
        # is [-t_x^T G, t_p].  Do not freeze k or replace r by F(x) afterwards.
        for _ in range(10):
            ky = base * exp(state[-1] / self.scale)
            eq = self._equation(ky)
            r = state[:-1]
            x = eq.free - (eq.blocks @ r.reshape(-1, 4, 1)).ravel()
            x[2:4] = 0.0
            residual = r - eq.reaction(x)
            z = np.r_[x, state[-1]]
            gap = normal @ (z - seed)
            if (
                np.max(abs(residual)) < _FORCE
                and np.max(abs(eq.residual(x))) < _MOTION
                and abs(gap) < _SECTION
            ):
                return ky, self.ports._recover(eq.phasor(x), eq.phasor(r)), z
            slope = -(normal[:-1].reshape(-1, 1, 4) @ eq.blocks).ravel()
            slope[2:4] = 0.0
            row = np.r_[slope, normal[-1]]
            state -= _linear(self._force_jac(eq, x), row, np.r_[residual, gap])
            state[2:4] = 0.0
        raise ArithmeticError("Reaction correction limit")

    def advance(self, point, ds):
        """One oriented pseudo-arclength step of length ds (µm)."""
        self._check(point)
        if not 0 < ds < np.inf:
            raise ValueError("Expected a positive finite arclength step")
        normal = point.tangent
        seed = np.r_[_pairs(point.solution[0]), 0.0] + ds * normal
        trial, state = self._motion(point.ky, seed, normal)
        ky, solution, z = self._reaction(point.ky, seed, normal, state)
        if np.max(abs(trial - solution[0])) > 1e-7 or np.linalg.norm(z - seed) > 1.1 * ds:
            raise ArithmeticError("Correction too far from predictor")
        joint.check_history(self._law(ky), trial, solution[0])
        result = self._accept(ky, solution, normal, point._stamp)
        if result.tangent @ normal < 0.3:
            raise ArithmeticError("Refine around a sharp turn")
        return result

    def intersect(self, left, right, ky):
        """Re-solve one fixed-k section inside two consecutive monotone points.

        Check for turns before using this method.  Multiple crossings within
        a step can be missed.  Interpolation supplies only an initial guess.
        """
        self._check(left)
        self._check(right)
        if right._parent is not left._stamp or not min(left.ky, right.ky) < ky < max(
            left.ky, right.ky
        ):
            raise ValueError("Expected a strict bracket of consecutive oriented points")
        width = log(right.ky / left.ky)
        if any(width * p.tangent[-1] <= 0 for p in (left, right)):
            raise ArithmeticError("Split the step at the turn before resection")
        u = log(ky / left.ky) / width
        a, b = left.solution[0], right.solution[0]
        eq = self._equation(ky)

        def derivative(p):
            return eq.phasor(p.tangent[:-1]) * (self.scale / p.tangent[-1])

        seed = (
            (1 + 2 * u) * (1 - u) ** 2 * a
            + u**2 * (3 - 2 * u) * b
            + width * u * (1 - u) * ((1 - u) * derivative(left) - u * derivative(right))
        )
        law = self._law(ky)
        result = self.ports.solve(law, self.order, seed=seed)
        solution = self.ports.polish(law, result)
        if np.max(abs(solution[0] - seed)) > max(1e-7, np.max(abs(a - b))):
            raise SectionJump("Fixed-stiffness correction left the local branch")
        hit = self._accept(ky, solution, left.tangent)
        # Check location along the predictor as well as Newton displacement.
        # A nearby second root can also have a vanishing residual.

        def projection(point):
            return left.tangent[:-1] @ _pairs(point.solution[0] - a) + (
                left.tangent[-1] * self.scale * log(point.ky / left.ky)
            )

        if width * hit.tangent[-1] <= 0 or not 0 < projection(hit) < projection(right):
            raise SectionJump("Fixed-stiffness correction outside the oriented segment")
        return hit
