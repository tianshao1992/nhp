"""Offline checks on synthetic contacts, with independent event and energy references."""

import unittest

import numpy as np

from nhp.fem import FEMatrices
from nhp.forces.analytic.friction import prepare
from nhp.forces.friction import Friction
from research.blade_contact.jenkins import Law, project
from research.blade_contact.petrov import Structure


class Jenkins3DTests(unittest.TestCase):
    def test_stick_history_independent_of_phase(self):
        law = Law(1, 1, 1, 1)
        q = np.zeros((2, 3, 3))
        q[:, 1, 0] = 1.2
        q[:, 1, 1] = q[:, 2, 2] = [0.5, -0.5]
        f, _, sliding, _ = project(q, law)
        self.assertFalse(sliding.any())
        np.testing.assert_allclose(f[:, 1:, 0], [[0.5, 0], [0.5, 0]], atol=1e-12)
        np.testing.assert_allclose(f[:, :, 1:], q[:, :, 1:])

    def test_geometric_intersection_with_two_active_limits(self):
        # E=(0.7, +/-0.8) requires a horizontal offset c=-0.1 at unit friction limit.
        q = np.zeros((1, 3, 3))
        q[0, 1, 0], q[0, 2, 1] = 0.7, 0.8
        f, _, sliding, _ = project(q, Law(1, 1, 1, 1))
        np.testing.assert_allclose(f[0, 1:, 0], [0.6, 0], atol=1e-12)
        self.assertFalse(sliding[0])

    def test_rotating_shear_and_shallow_slip(self):
        radii = np.array([1.2, 1.01])
        q = np.zeros((2, 3, 3))
        q[:, 1, 1] = q[:, 2, 2] = radii
        exact = 2 * np.pi * np.sqrt(radii**2 - 1)
        for method in ("return", "chord"):
            values, _, slide, closure = project(q, Law(1, 1, 1, 1, 64, method))
            self.assertTrue(slide.all())
            self.assertLess(max(closure), 1e-10)
            work = np.pi * radii * (values[:, 2, 1] - values[:, 1, 2])
            if method == "return":
                coarse = abs(work - exact)
            else:
                self.assertTrue((abs(work - exact) < coarse / 5).all())

    def test_lift_off_matches_existing_single_tangent_event_solver(self):
        pairs = np.zeros((2, 2, 2))
        pairs[0, 0] = [0.15, 0]
        pairs[1] = [[1.4, 1.1], [-0.7, 0.7]]
        force = Friction((0, 1), 1, 1, 1, 1, integration="event")
        reference = prepare(force, pairs, 512).force.reshape(-1, 2)[[0, 2, 3]]
        q = np.array([[[0.0, 1.1, 0.7], [0.15, 1.4, -0.7], [0.0, 0.0, 0.0]]])
        values, opened, _, _ = project(q, Law(1, 1, 1, 1, 512))
        np.testing.assert_allclose(values[0, 0], reference[:, 1], atol=1e-12)
        np.testing.assert_allclose(values[0, 1], reference[:, 0], atol=1e-5)
        self.assertGreater(opened[0], 0)

    def test_grazing_and_detachment(self):
        q = np.array(
            [
                [[-2.0, 0.0, 0.0], [3.0, 2.0, 1.0], [4.0, 2.0, 3.0]],
                [[0.0, 1.00001, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]],
            ]
        )
        f, opened, _, _ = project(q, Law(1, 1, 1, 0, 64))
        np.testing.assert_allclose(f[0, 0], [-1, 0, 0], atol=1e-13)
        np.testing.assert_allclose(f[:, 1:], 0, atol=1e-13)
        self.assertEqual(opened[0], 1)
        self.assertAlmostEqual(opened[1], np.arccos(1 / 1.00001) / np.pi)

    def test_elastic_arc_has_zero_work(self):
        q = np.array([[[-1.0, 1, 0, 0, 0], [0, 0.5, 0, 0, -0.1], [0, 0, 0, 0, 0]]])
        force, opened, slip, _ = project(q, Law(1, 1, 1, 1))
        self.assertFalse(slip[0])
        self.assertAlmostEqual(opened[0], 0.5)
        self.assertAlmostEqual(-0.5 * force[0, 1, 2] - 0.2 * force[0, 1, 3], 0.0, places=12)

    def test_condensation_matches_full_sticking_response(self):
        b = np.c_[np.eye(3), -np.eye(3)]
        fe = FEMatrices(M=np.eye(6), C=0.2 * np.eye(6), K=np.diag(np.arange(4, 10)))
        model = Structure(fe, b, 1, 0.1)
        law = Law(20, 12, 10, 0.5)
        result = model.at(1.0, 3).solve(law)
        z = model.k - model.m + 1j * model.c + b.T @ np.diag([20, 12, 12]) @ b
        self.assertAlmostEqual(result.fundamental, abs(np.linalg.solve(z, model.f)[1]))
        self.assertLess(result.energy_error, 1e-12)
        self.assertLess(result.residual, 1e-11)
