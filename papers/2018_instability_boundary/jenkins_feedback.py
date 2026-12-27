"""接头记忆与结构失稳 / Forced smooth counterexample for two-tangent friction.

Run python -m papers.2018_instability_boundary.jenkins_feedback
The exact 3-DOF orbit is manufactured here. It is not a paper or disk geometry.
"""

from dataclasses import dataclass
from math import acos, cos, sin, sqrt, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from nhp.analysis.jenkins_memory import memory
from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance


@dataclass(frozen=True)
class Model:
    """Unit mass. Structural order (t1,t2,n), contact order (n,t1,t2)."""

    coupling: float = 0.6
    gain: float = 1.0  # dR/dn = gain μ kn. Set 0 only for the frozen-feedback control.
    c: float = 0.015
    amplitude: float = 2.4
    law: Law = Law(1.0, 0.5, 2.5, 0.4, 64, "continuous", 1e-11)

    def __post_init__(self):
        if not abs(self.coupling) < sqrt(0.5) or not 0 < self.c < np.inf:
            raise ValueError("Require positive definite K and positive damping")
        if not 0 <= self.gain <= 1 or self.law.method != "continuous":
            raise ValueError("Require continuous friction with 0 <= gain <= 1")
        if not 0 < self.radius < self.law.kt * self.amplitude < np.inf:
            raise ValueError("Require a positive radius and strict full slip")

    @property
    def K(self):
        return np.array([[0.5, 0, self.coupling], [0, 0.5, 0], [self.coupling, 0, 1.0]])

    @property
    def radius(self):
        return self.law.mu * self.law.preload

    @property
    def lead(self):
        return acos(self.radius / (self.law.kt * self.amplitude))

    @property
    def gamma(self):
        return self.law.kt * self.amplitude * sin(self.lead) / self.radius

    @property
    def slope(self):
        return self.gain * self.law.mu * self.law.kn

    def state(self, t):
        """精确受迫轨道 / Unwrapped angle φ=t+α avoids a discontinuity at 2π."""
        a = self.amplitude
        return np.array([a * cos(t), a * sin(t), 0.0, -a * sin(t), a * cos(t), 0.0, t + self.lead])

    def drive(self, t):
        # The drive compensates changes of structural coupling. Keep it fixed for each IVP.
        y = self.state(t)
        f = (self.K - np.eye(3)) @ y[:3] + self.c * y[3:6]
        f[:2] += self.radius * np.array([cos(y[6]), sin(y[6])])
        return f

    def system(self, t, y):
        """原方程 / Stop if the assumed contact regime changes."""
        x, v, phi = y[:3], y[3:6], y[6]
        radius = self.radius + self.slope * x[2]
        u = np.array([cos(phi), sin(phi)])
        speed = self.law.kt * v[:2]
        lam = u @ speed - self.slope * v[2]
        if self.law.preload + self.law.kn * x[2] <= 0 or radius <= 0 or lam <= 0:
            raise ArithmeticError("Outside the strict full-slip model")
        a = self.drive(t) - self.K @ x - self.c * v
        a[:2] -= radius * u
        a[2] -= self.law.kn * x[2]
        return np.r_[v, a, (u[0] * speed[1] - u[1] * speed[0]) / radius]

    def linear(self, t):
        """七维变分 / δT = u δR + R u_perp δφ, evaluated on the nominal orbit."""
        phi = t + self.lead
        u = np.array([cos(phi), sin(phi)])
        transverse = np.array([-u[1], u[0]])
        data = np.zeros((7, 7))
        data[:3, 3:6] = np.eye(3)
        data[3:6, :3] = -self.K
        data[3:6, 3:6] = -self.c * np.eye(3)
        data[5, 2] -= self.law.kn
        data[3:5, 2] -= self.slope * u
        data[3:5, 6] = -self.radius * transverse
        data[6, 2] = -self.slope / self.radius
        data[6, 3:5] = self.law.kt / self.radius * transverse
        data[6, 6] = -self.gamma
        return data

    @staticmethod
    def _integrate(f, y, rtol):
        result = solve_ivp(
            f, (0, tau), y, method="DOP853", rtol=rtol, atol=0.05 * rtol, max_step=tau / 48
        )
        if not result.success:
            raise ArithmeticError(result.message)
        return result.y[:, -1]

    def flow(self, rtol=1e-11):
        """Monodromy of the seven perturbations at a fixed forcing phase."""

        def rhs(t, v):
            return (self.linear(t) @ v.reshape(7, 7)).ravel()

        return self._integrate(rhs, np.eye(7).ravel(), rtol).reshape(7, 7)

    def nonlinear(self, delta, rtol=1e-12):
        return self._integrate(self.system, self.state(0) + delta, rtol) - self.state(tau)

    def difference(self, step=1e-5):
        """Independently advance 14 perturbed nonlinear trajectories."""
        if not 0 < step < np.inf:
            raise ValueError("Require a positive finite difference step")
        return np.column_stack(
            [(self.nonlinear(d) - self.nonlinear(-d)) / (2 * step) for d in step * np.eye(7)]
        )

    def contact(self):
        """Nominal physical displacement in H1 pairs (DC, cosine, sine)."""
        q = np.zeros((3, 3))
        q[1, 1] = q[2, 2] = self.amplitude
        return q

    def harmonic(self):
        """H1 displacement residual and smallest singular value in the physical model."""
        if self.gain != 1:
            raise ValueError("The NHP Coulomb tangent requires physical pressure feedback")
        B = np.eye(3)[[2, 0, 1]]
        g = [
            B @ np.linalg.solve(self.K + (1j * self.c * h - h * h) * np.eye(3), B.T) for h in [0, 1]
        ]
        f1 = B @ (self.drive(0) - 1j * self.drive(np.pi / 2))
        free = np.array([np.zeros(3), g[1] @ f1])
        eq = JenkinsBalance(g, free, [1], self.law)
        q = self.contact()[None]
        lin = eq.linearize(q)
        J = lin.jacobian @ np.eye(q.size)
        return np.max(abs(lin.residual)), np.linalg.svd(J, compute_uv=False)[-1]


def dominant(model):
    values = np.linalg.eigvals(model.flow())
    return values[np.argmax(abs(values))]


def boundary(build, left, right):
    """Locate one bracketed crossing, with no claim about other intervals."""

    def gap(value):
        return abs(dominant(build(value))) - 1

    root = brentq(gap, left, right, xtol=1e-12)
    if abs(gap(root)) > 1e-9:
        raise ArithmeticError("Unresolved critical multiplier")
    return root


def main():
    x = Model()
    q = np.array([x.law.kn, x.law.kt, x.law.kt])[:, None] * x.contact()
    print("prescribed joint radius", memory(q, x.law).radius)
    for x in [Model(0.0), Model(gain=0.0), Model()]:
        p = x.flow()
        print("k, gain", x.coupling, x.gain, "structural radius", max(abs(np.linalg.eigvals(p))))
        print(
            "return error",
            max(abs(x.nonlinear(np.zeros(7)))),
            "FD error",
            abs(p - x.difference()).max(),
        )
        if x.gain == 1:
            print("HB residual, sigma_min", *x.harmonic())
    for name, build, low, high in [
        ("coupling", Model, 0.4, 0.5),
        ("gain", lambda g: Model(gain=g), 0.4, 0.6),
    ]:
        root = boundary(build, low, high)
        print(name, root, "critical", dominant(build(root)))
        print("side radii", *(abs(dominant(build(root + d))) for d in (-1e-4, 1e-4)))
        if name == "coupling":
            print("HB residual, sigma_min", *build(root).harmonic())


if __name__ == "__main__":
    main()
