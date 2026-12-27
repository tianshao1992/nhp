"""连续双切向变分 / Compare local blocks to exact solutions and implicit HB gradients."""

import unittest
from dataclasses import replace

import numpy as np

from nhp.forces.analytic.friction import prepare
from nhp.forces.friction import Friction
from nhp.forces.jenkins import Law, project
from nhp.forces.jenkins_reference import ReferenceError
from nhp.forces.jenkins_tangent import TangentError, project_and_tangent
from nhp.forces.jenkins_variation import closed_tangent
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid, rotate
from nhp.harmonic.jenkins import pairs, refine_jenkins


def apply(blocks, q):
    return (blocks @ q.reshape(len(q), -1, 1)).reshape(q.shape)


class ContinuousTests(unittest.TestCase):
    law = Law(1, 1, 1, 1, method="continuous", rtol=1e-11)

    def test_circular_slide_and_loss_of_transversality(self):
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = 1
        with self.assertRaisesRegex(TangentError, "active"):
            project_and_tangent(q, self.law)
        for a in (1.4, 1.01):
            # First row of the exact shear coefficients = (1/a, −sqrt(1−1/a²)).
            force, *_, jac = project_and_tangent(a * q, self.law)
            b = np.sqrt(1 - a**-2)
            np.testing.assert_allclose(force[0, 1, 1:], [1 / a, -b], atol=2e-10, rtol=0)
            derivative = apply(jac, q)
            np.testing.assert_allclose(
                derivative[0, 1, 1:], [-1 / a**2, -1 / (a**3 * b)], atol=2e-9, rtol=0
            )
            np.testing.assert_allclose(jac[0, 3:, [3, 6]], 0, atol=2e-12)

    def test_collinear_matches_scalar_event_tangent(self):
        q = np.array([[0, 0.09, 0.06, 0, 0], [0, 1.5, 0.1, 0, 0.2], [0] * 5])
        force = Friction((0, 1), 1, 1, 1, 1, integration="event")
        data = np.insert(q[[1, 0]], 1, 0.0, axis=1).T.reshape(-1, 2, 2)
        exact = prepare(force, data, 64)
        keep = np.r_[0, 2:6]
        index = (keep + keep)[:, None] + np.array([1, 0])
        ix = index.T.ravel()
        f, *_, jac = project_and_tangent(q[None], self.law)
        np.testing.assert_allclose(f[0, :2].ravel(), exact.force.ravel()[ix], atol=5e-11, rtol=0)
        np.testing.assert_allclose(
            jac[0, :10, :10], exact.jacobian[np.ix_(ix, ix)], atol=5e-10, rtol=0
        )

    def check_direction(self, q, law, atol):
        y, *_, blocks = project_and_tangent(q, law)
        dq = np.random.default_rng(42).normal(size=q.shape)
        step = 1e-6
        fd = (project(q + step * dq, law)[0] - project(q - step * dq, law)[0]) / (2 * step)
        change = apply(blocks, dq)
        np.testing.assert_allclose(change, fd, atol=atol, rtol=0)
        # An arbitrary time origin rotates both the force and its first variation.
        angle = 0.739
        z, *_, jac = project_and_tangent(rotate(q, angle), law)
        np.testing.assert_allclose(z, rotate(y, angle), atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            apply(jac, rotate(dq, angle)), rotate(change, angle), atol=1e-9, rtol=0
        )

    def test_static_offset_zero_one_and_two_active_phases(self):
        q = np.zeros((3, 3, 3))
        # A single active phase moves with both shear and pressure.
        phi = 0.4
        q[1, 0, 2] = -0.2
        q[1, 1] = [1.05, 0.25 * np.cos(phi), -0.2 + 0.25 * np.sin(phi)]
        q[1, 2] = [0, -0.4 * np.sin(phi), 0.4 * np.cos(phi)]
        q[2, 1, 0], q[2, 2, 1] = 1, 0.6
        self.check_direction(q, self.law, 3e-8)

    def test_mixed_surface_including_detachment(self):
        q = np.zeros((3, 3, 5))
        q[0, 0, 0] = -1.5
        q[1, 0, :2] = [-1, 1]
        q[1, 1, 2], q[1, 2, 1] = 2, 0.6
        q[2, 0, 2] = 0.14
        q[2, 1, 2], q[2, 2, 3] = 1.56, 0.5
        _, opening, slip, _, jac = project_and_tangent(q, self.law)
        np.testing.assert_allclose(opening, [1, 0.5, 0], atol=1e-12)
        np.testing.assert_array_equal(slip, [False, True, True])
        np.testing.assert_array_equal(jac[0], 0)
        self.check_direction(q, self.law, 1e-7)
        self.check_direction(q, replace(self.law, mu=0), 1e-8)

    def test_newton_and_adjoint_on_same_history(self):
        g = np.array([0.1 * np.eye(3), (0.2 - 0.3j) * np.eye(3)])
        free = np.array([[0, 0, 0], [0.3j, 1.72, 1.37j]])
        eq = JenkinsBalance(g, free, [1], self.law)
        orbit, lin = eq.newton(with_tangent=True)
        self.assertIs(orbit, lin.orbit)
        with self.assertRaisesRegex(ValueError, "ODE"):
            refine_jenkins(g, free, [1], self.law, max_samples=128)
        q = pairs(orbit.displacement[:, 0])
        self.assertLess(np.max(abs(eq.residual(q))), 1e-10)
        self.assertGreater(orbit.work.sum(), 0)
        locked = JenkinsBalance(g, free, [1], self.law, grid=PhaseGrid(2))
        y = np.random.default_rng(17).normal(size=q.size)
        np.testing.assert_allclose(lin.jacobian @ y, locked.linearize(q).jacobian @ y, atol=1e-9)
        adjoint = lin.solve(y.reshape(q.shape), transpose=True)
        for key, step in (("preload", 1e-5), ("mu", 1e-5), ("kn", 1e-5), ("kt", 1e-5)):
            values = []
            for sign in (-1, 1):
                law = replace(self.law, **{key: 1 + step * sign})
                state, _ = JenkinsBalance(g, free, [1], law).newton(
                    orbit.displacement, tol=1e-12, with_tangent=True
                )
                values.append(y @ pairs(state.displacement[:, 0]).ravel())
            derivative = (values[1] - values[0]) / (2 * step)
            self.assertAlmostEqual(-np.vdot(adjoint, lin.partials[key]), derivative, delta=1e-7)
        with self.assertRaisesRegex(ValueError, "analytic"):
            eq.newton(with_tangent=True, fallback=1e-6)

    def test_invalid_and_grazing(self):
        q = np.zeros((1, 3, 3))
        with self.assertRaises(ValueError):
            replace(self.law, rtol=0)
        with self.assertRaises(ValueError):
            _ = self.law.cycle
        with self.assertRaises(ValueError):
            project_and_tangent(q.astype(complex), self.law)
        q[0, 0, 1] = 1
        with self.assertRaises(ReferenceError):
            project_and_tangent(q, self.law, fallback=1e-7)
        q[0, 0, 1] = 2
        with self.assertRaises(ReferenceError):
            closed_tangent(q, self.law)
