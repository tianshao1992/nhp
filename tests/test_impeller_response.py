"""Curved T6 projection and independent frequency solves on a small mock sector."""

import unittest

import numpy as np
from scipy import sparse

from research.mistuning.impeller_response import project, response, spectrum
from research.mistuning.reduction import Sector


class ImpellerResponseTest(unittest.TestCase):
    def test_nearest_interior_foot_and_rigid_rotation(self):
        uv = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5]])
        x = np.c_[uv, np.zeros(6)]
        point = np.array([[0.04, 0.25, 0.01]])
        faces = np.stack([x, x + [-0.2, 0, 0.08]])
        weights, ids, gap = project(point, faces, offset_rotation=True)
        self.assertEqual(ids[0], 0)
        self.assertAlmostEqual(gap[0], 0.01)
        self.assertEqual(project(point, faces)[1][0], 0)
        w = weights[0]
        np.testing.assert_allclose(w.sum(axis=0), np.eye(3), atol=1e-14)
        rot = np.array([0.3, -0.2, 0.7])
        u = np.einsum("ijk,ik->j", w, np.cross(rot, x))
        np.testing.assert_allclose(u, np.cross(rot, point[0]), atol=1e-14)
        f = np.array([0.2, 0.3, 1.0])
        traction = w.transpose(0, 2, 1) @ f
        np.testing.assert_allclose(np.cross(x, traction).sum(0), np.cross(point[0], f))

    def test_axisymmetric_wave_can_supply_more_than_two_modes(self):
        class Separated:
            k = sparse.diags(np.arange(1.0, 17) ** 2, format="csr")
            m = sparse.eye(16, format="csr")

            def trace(self, j, n):
                # Put the lowest three modes in the zero wave alone.
                return self.m if not j else self.m[:, 3:]

        expected = np.r_[1, 2, 3, np.full(7, 4)] / (2 * np.pi)
        np.testing.assert_allclose(spectrum(Separated(), "scipy"), expected, rtol=1e-9)

    def test_curved_projection_and_boundary(self):
        uv = np.array([[0.0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5]])
        xyz = np.c_[uv, 0.1 * uv[:, 0] ** 2]
        point = np.array([0.2, 0.3, 0.004])
        normal = np.array([-0.04, 0, 1])
        normal /= np.linalg.norm(normal)
        faces = np.array([xyz, xyz + [1.1, 0, 0]])
        weights, ids, gap = project(np.array([point + 0.002 * normal, xyz[1]]), faces)
        np.testing.assert_array_equal(ids, [0, 0])
        np.testing.assert_allclose(weights.sum(1), 1.0)
        np.testing.assert_allclose(weights @ xyz, [point, xyz[1]], atol=1e-12)
        np.testing.assert_allclose(gap, [0.002, 0], atol=1e-13)
        with self.assertRaisesRegex(ValueError, "outside"):
            project(np.array([[0.8, 0.8, 0.0]]), faces[:1])

    def test_shifted_and_direct_match_and_small_budget_fails(self):
        k = np.diag([10.0, 16.0, 24.0, 35.0])
        m = np.eye(4)
        t = sparse.eye(4, format="csr")
        f = np.array([1.0, 0.5, 2.0, 1.0])
        part = Sector(sparse.csr_matrix(k), sparse.csr_matrix(m), 0 * t, t, 0 * t, f, 1)
        hz = np.array([0.10, 0.31, 0.70, 0.50])
        reference = 0.5 / ((1 + 0.02j) * 16.0 - (2 * np.pi * hz) ** 2)
        for flag in (True, False):
            u, err, _ = response(part, hz, "scipy", direct=flag, tol=1e-10)
            np.testing.assert_allclose(u, reference, atol=1e-11)
            self.assertLess(err.max(), 1e-10)
        with self.assertRaises(ArithmeticError):
            response(part, hz, "scipy", dimension=1)
        with self.assertRaises(ValueError):
            response(part, hz, "scipy", direct=True, reuse=True)
