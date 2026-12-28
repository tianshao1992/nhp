"""Strict positive contact, unknown initial memory and per-point periodic transfers."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np

from nhp.forces import jenkins_transfer as transfer
from nhp.forces.jenkins import Law, project
from nhp.forces.jenkins_reference import ReferenceError
from nhp.forces.jenkins_tangent import TangentError, preload_derivative
from nhp.forces.jenkins_variation import closed_tangent
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid, rotate
from nhp.harmonic.jenkins import pairs
from papers.geometry import MESH
from papers.shroud import sectors, surface


def action(blocks, q):
    return (blocks @ q.reshape(len(q), -1, 1)).reshape(q.shape)


class JenkinsTransferTests(unittest.TestCase):
    law = Law(1, 1, 1, 1, method="continuous", rtol=1e-11)

    def test_selected_tangent_replays_with_the_independent_ode(self):
        law = replace(self.law, transfer=True)
        g = np.array([np.eye(3), np.eye(3) * (0.01 - 0.03j)])
        free = np.array([[0, 0, 0], [0, 1.1, -1.1j]])
        eq = JenkinsBalance(g, free, [1.0], law)
        initial = free.reshape(2, 1, 3)
        with patch.object(transfer, "_matrices", wraps=transfer._matrices) as build:
            point, lin = eq.newton(initial, with_tangent=True)
            self.assertGreater(build.call_count, 1)
        q = pairs(point.displacement.reshape(2, 3))
        with patch.object(transfer, "_matrices", side_effect=AssertionError):
            self.assertLess(np.max(abs(eq.residual(q))), 1e-10)
            np.testing.assert_allclose(eq.orbit(q).reaction, lin.reaction, atol=1e-10, rtol=0)
        with self.assertRaises(ValueError):
            replace(law, method="return")
        with self.assertRaisesRegex(ReferenceError, "Ill-conditioned"):
            eq.linearize(pairs(1.4 * free / 1.1))

    def test_unknown_initial_memory_on_a_rotating_trajectory(self):
        q = np.zeros((2, 3, 3))
        q[:, 1, 1] = q[:, 2, 2] = 1
        a = np.array([1.01, 1.10])
        b = np.sqrt(1 - a**-2)
        # Many shooting iterations, but one set of matrices per point.
        with patch.object(transfer, "_matrices", wraps=transfer._matrices) as build:
            force, opening, slip, defect, jac = transfer.project_and_tangent(
                a[:, None, None] * q, self.law
            )
        self.assertEqual(build.call_count, 2)
        np.testing.assert_array_equal(opening, 0)
        self.assertTrue(slip.all())
        self.assertLess(defect.max(), 1e-11)
        np.testing.assert_allclose(
            force[:, 1, 1:], np.column_stack([1 / a, -b]), atol=1e-10, rtol=0
        )
        exact = np.column_stack([-1 / a**2, -1 / (a**3 * b)])
        np.testing.assert_allclose(action(jac, q)[:, 1, 1:], exact, atol=2e-9, rtol=0)

    def test_multiple_slides_and_phase_origin(self):
        q = np.array([[[0.0, 0.09, 0.06, 0, 0], [0, 1.5, 0.1, 0, 0.2], [0.0, 0.08, 0.1, 0.17, 0]]])
        old = closed_tangent(q, self.law, rtol=self.law.rtol)
        saved = q.copy()
        force, *_, jac = transfer.project_and_tangent(q, self.law)
        np.testing.assert_array_equal(q, saved)
        np.testing.assert_allclose(force, old[0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(jac, old[-1], atol=1e-9, rtol=0)
        direction = np.random.default_rng(47).normal(size=q.shape)
        change = action(jac, direction)
        a = 0.739
        shifted, *_, j = transfer.project_and_tangent(rotate(q, a), self.law)
        np.testing.assert_allclose(shifted, rotate(force, a), atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            action(j, rotate(direction, a)), rotate(change, a), atol=1e-9, rtol=0
        )
        step = 1e-6
        fd = (
            project(q + step * direction, self.law)[0] - project(q - step * direction, self.law)[0]
        ) / (2 * step)
        np.testing.assert_allclose(change, fd, atol=1e-7, rtol=0)
        plus = project(q, replace(self.law, preload=1 + step))[0]
        minus = project(q, replace(self.law, preload=1 - step))[0]
        np.testing.assert_allclose(
            preload_derivative(jac), (plus - minus) / (2 * step), atol=1e-7, rtol=0
        )

    def test_static_offsets_and_zero_friction_build_no_transfer(self):
        q = np.zeros((3, 3, 3))
        q[1, 1, :2] = [1, 0.2]
        q[2, 1, 0], q[2, 2, 1] = 1, 0.6
        for law in (self.law, replace(self.law, mu=0)):
            with patch.object(transfer, "_matrices") as build:
                actual = transfer.project_and_tangent(q, law)
            build.assert_not_called()
            for a, b in zip(actual, closed_tangent(q, law, rtol=law.rtol)):
                np.testing.assert_array_equal(a, b)

    def test_pressure_and_conditioning_guards(self):
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = 1
        with self.assertRaises(TangentError):
            transfer.project_and_tangent(q, self.law)
        with self.assertRaisesRegex(ReferenceError, "Ill-conditioned"):
            transfer.project_and_tangent(1.4 * q, self.law)
        # The original angle equation is well posed for the same physical path.
        force, *_ = closed_tangent(1.4 * q, self.law)
        self.assertAlmostEqual(force[0, 1, 1], 1 / 1.4, places=9)
        with self.assertRaises(ValueError):
            transfer.project_and_tangent(q, self.law, fallback=1e-6)
        for level in [1.0, 1.2]:
            q[0, 0, 1] = level
            with self.assertRaisesRegex(ReferenceError, "positive"):
                transfer.project_and_tangent(q, self.law)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_h7_shroud_held_orbit(self):
        frames, area, face = sectors(1)
        hz = 2778.917705622616
        maps = [frames[h % 2].direct(tau * hz * h) for h in range(8)]
        g, free = surface(face, area, 0).project(maps)
        law = Law(0.22, 0.10, 2.2423279961586036, 0.30, 512)
        seed = JenkinsBalance(g, free, area, law, grid=PhaseGrid(2)).newton(fallback=1e-7)
        law = replace(law, method="continuous", samples=64, rtol=1e-11)
        q = pairs(seed.displacement.reshape(8, -1)) * np.array([law.kn, law.kt, law.kt])[:, None]
        q = q[[0, 7, 15]]
        old = closed_tangent(q, law, rtol=law.rtol)
        new = transfer.project_and_tangent(q, law)
        self.assertTrue(new[2].all())
        self.assertLess(new[3].max(), 1e-10)
        np.testing.assert_allclose(new[0], old[0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(new[-1], old[-1], atol=1e-9, rtol=0)


if __name__ == "__main__":
    unittest.main()
