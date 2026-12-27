"""Complex reciprocal updates and their effect on a distributed Jenkins tangent."""

import unittest
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import numpy as np
from scipy.sparse import eye

from nhp.fem.directional import directional_receptance
from nhp.forces.jenkins import Law
from papers.shroud import Anchor, Surface

port = import_module("papers.2018_instability_boundary.port_folds")


class DirectionalTests(unittest.TestCase):
    def test_complex_symmetric_preserves_action_and_rank(self):
        rng = np.random.default_rng(12)

        def draw(n):
            return rng.normal(size=(8, n)) + 1j * rng.normal(size=(8, n))

        g, exact = draw(8), draw(8)
        g, exact = g + g.T, exact + exact.T
        x, y = draw(2).T
        loads = np.column_stack([x, 1e-18 * y, 2 * x, np.zeros_like(x)])
        calls = []

        def action(u):
            calls.append(u.shape)
            return exact @ u

        corrected, count = directional_receptance(g, loads, action)
        self.assertEqual(calls, [(8, 2)])
        self.assertEqual(count, 2)
        self.assertLessEqual(np.linalg.matrix_rank(corrected - g, tol=1e-11), 4)
        np.testing.assert_allclose(corrected, corrected.T, atol=1e-12)
        np.testing.assert_allclose(corrected @ x, exact @ x, atol=1e-11)
        np.testing.assert_allclose(corrected @ y, exact @ y, atol=1e-11)

    def test_rejects_hermitian_but_nonreciprocal(self):
        g = np.eye(2)
        a = np.array([[1, 1j], [-1j, 3]])
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            directional_receptance(g, g, lambda u: a @ u)
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            directional_receptance(a, g, lambda u: u)

    def test_zero_and_malformed_directions(self):
        g = np.eye(2)
        corrected, count = directional_receptance(g, np.zeros((2, 3)), self.fail)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(g, corrected)
        with self.assertRaises(ValueError):
            directional_receptance(g, np.eye(3), self.fail)
        with self.assertRaises(ValueError):
            directional_receptance(g, g, lambda u: u[0])

    def test_load_only_can_match_residual_while_missing_tangent(self):
        # 取全粘线性区，排除事件误差。One normal displacement plus a radial variation.
        surface = Surface(np.ones(1), eye(3, format="csr"))
        modes = [(np.array([1e6]), np.zeros((4, 1)))] * 2
        estimate = Anchor(surface, Law(1, 1, 5, 0.3), [np.eye(4), np.zeros((4, 4))], modes, 100.0)
        actual = replace(estimate, base=[np.eye(4), np.eye(4, dtype=complex) * (1 - 0.2j)])
        q = np.zeros((1, 3, 3))
        q[0, 0, 1] = 0.5
        v = np.zeros_like(q)
        v[0, 1, 2] = 1.0
        direction = v.ravel()
        point = SimpleNamespace(q=q, tangent=np.r_[direction, 0.0])
        reference = actual.balance(100).linearize(q)
        for use, count in ((False, 1), (True, 2)):
            model, n = port.local(
                estimate, 100, [point], lambda h, u: actual.base[h] @ u, tangent=use
            )
            self.assertEqual(n, count)
            system = model.balance(100).linearize(q)
            np.testing.assert_allclose(system.residual, reference.residual, atol=1e-12)
            delta = np.linalg.norm(system.jacobian @ direction - reference.jacobian @ direction)
            if use:
                self.assertLess(delta, 1e-12)
            else:
                self.assertGreater(delta, 0.5)
