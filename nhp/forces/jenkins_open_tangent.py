"""分离接触弧的连续切线 / Variation of the two-tangent history with lift-off.

All variations are taken at fixed physical phase θ. The logarithmic coordinate
merely sets the independent variable for the ODE on the nominal orbit.
"""

from math import cos, sin

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from .analytic.fourier import basis, interval_matrix, weights
from .jenkins_open import _point, _validated
from .jenkins_reference import _NODES, _WEIGHTS, ReferenceError


def _unit(frame, angle):
    return frame @ [cos(angle), sin(angle)]


class _Variation:
    def __init__(self, arc, mu):
        self.arc = arc
        self.mu = mu
        self.w = len(arc.keep)
        self.weights = weights(arc.h + 1)[arc.keep]
        self.identity = np.eye(3 * self.w)[self.w :].reshape(2, self.w, 3 * self.w)
        self.tol = 32 * np.sqrt(np.finfo(float).eps) * np.max(abs(arc.q))
        self.da = self.event(arc.a)
        self.db = self.event(arc.b)

    def rows(self, theta, order=0):
        """δR and δE at fixed phase. No area or stiffness is part of this map."""
        grid = basis(theta, self.arc.h + 1, order)[self.arc.keep]
        jac = np.kron(np.eye(3), grid)
        return self.mu * jac[0], jac[1:]

    def event(self, theta):
        dr = self.rows(theta)[0]
        slope = (self.arc.rate[0] @ np.exp(theta * self.arc.order)).real
        if abs(slope) <= self.tol:
            raise ReferenceError("Unresolved grazing derivative")
        return -dr / slope

    def stick(self, left, right, c, dc):
        """Project δT=δE+δc. Reject an interior touch with no transverse crossing."""
        arc = self.arc
        t, gap = arc.cuts(left, c)
        candidates = (t > left + 1e-7) & (t < right - 1e-7) & (abs(gap) <= 16 * arc.guard)
        for theta in t[candidates]:
            r, x, y = arc.values(theta)
            dr, dx, dy = (arc.rate @ np.exp(theta * arc.order)).real
            if abs((x + c[0]) * dx + (y + c[1]) * dy - r * dr) <= r * self.tol:
                raise ReferenceError("Grazing touch within a sticking segment")
        coeff = self.identity.copy()
        coeff[:, 0] += dc
        panel = interval_matrix(arc.h + 1, left, right)[np.ix_(arc.keep, arc.keep)]
        return panel @ coeff

    def initial(self, start, frame, solution, dc):
        """η=R δφ. At recontact the initial angle and the event both move."""
        arc = self.arc
        transverse = frame[:, 1]
        dr, dx, dy = (arc.rate @ np.exp(start * arc.order)).real
        if start > arc.a:
            if frame[:, 0] @ [dx, dy] - dr <= self.tol:
                raise ReferenceError("Nontransverse slip entry")
            return transverse @ (self.rows(start)[1] + dc)
        speed = np.hypot(dx, dy)
        if speed - dr <= self.tol:
            raise ReferenceError("Nontransverse recontact")
        gamma = solution.y[0, 0] / arc.eps
        return (arc.eps * dr / speed) * (
            transverse @ self.rows(start, 1)[1] - gamma * self.rows(start)[0]
        )

    def evolution(self, frame, solution, initial):
        """dη/dz + (Jλ/R) η = J u⊥·δE′ − (dφ/dz)δR, J=dθ/dz."""
        arc = self.arc
        w = self.w

        def coefficients(z):
            theta = arc.a + arc.length * expit(z)
            jac = arc.length * expit(z) * expit(-z)
            ratio, (dr, x, y) = arc.transformed(z)
            ux, uy = _unit(frame, solution.sol(z)[0])
            damping = ratio * (ux * x + uy * y - dr)
            angular = ratio * (ux * y - uy * x)
            return theta, jac, damping, angular, ux, uy

        def rhs(z, eta):
            theta, jac, damping, angular, ux, uy = coefficients(z)
            # Evaluate B and B′ together in [1,cos,sin,...] order.
            wave = np.exp(theta * arc.order)
            derivative = wave * arc.order
            out = -damping * eta
            out[0] -= self.mu * angular
            out[1:w:2] -= self.mu * angular * wave.real
            out[2:w:2] -= self.mu * angular * wave.imag
            slope = np.empty(w)
            slope[0], slope[1::2], slope[2::2] = 0.0, derivative.real, derivative.imag
            out[w : 2 * w] -= jac * uy * slope
            out[2 * w :] += jac * ux * slope
            return out

        solver = {"method": "DOP853"}
        if arc.stiff:
            solver = {"method": "Radau", "jac": lambda z, y: -coefficients(z)[2] * np.eye(len(y))}
        result = solve_ivp(
            rhs,
            (solution.t[0], solution.t[-1]),
            initial,
            **solver,
            rtol=arc.rtol,
            atol=0.05 * arc.rtol,
            max_step=arc.step,
            dense_output=True,
        )
        if not result.success or not np.isfinite(result.y).all():
            raise ReferenceError("Unresolved sliding variation")
        return result

    def edge(self, z, frame, solution, motion):
        """Moving cut. The change of cut width cancels against the adjacent tail."""
        arc = self.arc
        grid = basis(arc.a + arc.length * expit(z), arc.h + 1)[arc.keep]
        radius = arc.length * expit(z) * expit(-z) / arc.transformed(z)[0]
        shear = radius * _unit(frame, solution.sol(z)[0])
        return np.outer(shear, self.weights * grid)[:, :, None] * motion

    def transverse_tail(self, frame, solution, eta):
        """At fixed distance s=b−θ the variation H=η+Rφ′δb can decay as slowly as s^κ."""
        arc = self.arc
        u = _unit(frame, solution.y[0, -1])
        transverse = np.array([-u[1], u[0]])
        dr, dx, dy = (arc.rate @ arc.ends[1]).real
        loading = u @ [dx, dy] - dr
        if loading <= self.tol:
            raise ReferenceError("Unresolved loading at separation")
        decay = loading / (-dr)
        velocity = arc.transformed(arc.bound)[1][1:]
        moving = eta.y[:, -1] + (transverse @ velocity) * self.db
        # ∫₀^ε H(s) ds ≈ ε H(ε)/(1+κ), κ=λ(b)/|R′(b)|.
        grid = basis(arc.b, arc.h + 1)[arc.keep]
        tail = arc.eps * moving / (1 + decay)
        return np.outer(transverse, self.weights * grid)[:, :, None] * tail

    def slide(self, start, stop, frame, solution, dc):
        arc = self.arc
        eta0 = self.initial(start, frame, solution, dc)
        eta = self.evolution(frame, solution, eta0)
        half = np.diff(eta.t)[:, None] / 2
        z = (eta.t[:-1, None] + half * (1 + _NODES)).ravel()
        grid = basis(arc.a + arc.length * expit(z), arc.h + 1)[:, arc.keep]
        angle = solution.sol(z)[0]
        ux, uy = frame @ np.array([np.cos(angle), np.sin(angle)])
        # At fixed θ: δT = u δR + u⊥ η.
        dt = np.array([-uy, ux])[..., None] * eta.sol(z).T
        dt[:, :, : self.w] += np.array([ux, uy])[..., None] * self.mu * grid[None]
        quadrature = (half * _WEIGHTS).ravel() * arc.length * expit(z) * expit(-z)
        tangent = (self.weights[:, None] * grid.T * quadrature) @ dt
        if start == arc.a:
            tangent -= self.edge(-arc.bound, frame, solution, self.da)
        if stop == arc.b:
            tangent += self.edge(arc.bound, frame, solution, self.db)
            tangent += self.transverse_tail(frame, solution, eta)
            return tangent, None, None

        # λ=0 at release, hence T′=E′. The moving release phase cancels from δc.
        u = _unit(frame, solution.y[0, -1])
        transverse = np.array([-u[1], u[0]])
        r, x, y = arc.values(stop)
        phase = np.exp(stop * arc.order)
        velocity = (arc.rate[1:] @ phase).real
        dr2, dx2, dy2 = ((arc.rate * arc.order) @ phase).real
        derivative = u @ [dx2, dy2] + (transverse @ velocity) ** 2 / r - dr2
        if derivative >= -self.tol:
            raise ReferenceError("Nontransverse slip release")
        dr, de = self.rows(stop)
        dc = np.outer(u, dr) + np.outer(transverse, eta.y[:, -1]) - de
        return tangent, r * u - [x, y], dc

    def integrate(self):
        arc = self.arc
        t = arc.a
        c = -arc.values(t)[1:]
        velocity = (arc.rate[1:] @ arc.ends[0]).real
        dc = -self.rows(t)[1] - np.outer(velocity, self.da)
        tangent = np.zeros_like(self.identity)
        for start, stop, frame, solution in arc.slides:
            if start > t:
                tangent += self.stick(t, start, c, dc)
            moment, c, dc = self.slide(start, stop, frame, solution, dc)
            tangent += moment
            t = stop
        if t < arc.b:
            tangent += self.stick(t, arc.b, c, dc)
        return tangent.reshape(2 * self.w, 3 * self.w)


def open_tangent(q, law, *, rtol=1e-10, panels=64):
    """Return (*jenkins_open.reference(q, law), J), one (3w,3w) block per point.

    All input points must separate for a nonzero time. Fully detached points
    have zero tangent. No finite-difference fallback at degenerate events.
    """
    q = _validated(q, rtol, panels)
    n, _, w = q.shape
    force = np.empty_like(q)
    opened, slipped, defect = np.zeros(n), np.zeros(n, bool), np.zeros(n)
    jac = np.zeros((n, 3 * w, 3 * w))
    for i, point in enumerate(q):
        arcs = []
        try:
            force[i], opened[i], slipped[i], defect[i] = _point(point, law, rtol, panels, arcs=arcs)
            for panel, arc in arcs:
                jac[i, :w, :w] += panel
                if arc is not None:
                    jac[i, w:] += _Variation(arc, law.mu).integrate()
        except ReferenceError as error:
            raise ReferenceError(f"Point {i}: {error}") from error
    return force, opened, slipped, defect, jac
