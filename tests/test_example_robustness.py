"""Structural sensitivities and box-constrained quadratic robustness."""

import unittest
from importlib import import_module

import numpy as np

case = import_module("examples.2009_response_robustness.run")


class RobustnessTest(unittest.TestCase):
    def test_structural_and_excitation_derivatives(self):
        p = case.system()
        q = case.solve(p, 3.65)
        data = case.sensitivities(p, 3.65, q)
        mixed = data[1].numpy()
        np.testing.assert_allclose(mixed, mixed.swapaxes(1, 2), atol=1e-11)
        checks = list(case.check_derivatives(3.65, q, case.peak(p, q), data))
        self.assertEqual(len(checks), 10)
        for row in checks:
            with self.subTest(parameter=row["direction"], order=row["order"]):
                tol = 5e-6 if row["order"] == 1 else 1e-3
                self.assertLess(row["q_relative_error"], tol)
                self.assertLess(row["g_error_scaled"], tol)

    def test_quadratic_search_includes_edge_interiors(self):
        # f=2y+y²−0.5(x−y/4)² has its largest magnitude on an edge, not a vertex.
        grad = np.array([0.0, 2.0])
        hess = np.array([[-1, 0.25], [0.25, 1.9375]])
        change, value = case.worst_case(grad, hess, np.ones(2))
        np.testing.assert_allclose(change, [0.25, 1])
        self.assertAlmostEqual(value, 3)

    def test_linear_limit_and_singular_hessian(self):
        grad = np.array([1.0, -2.0, 0.0])
        bounds = np.array([0.02, 0.03, 0.04])
        _, value = case.worst_case(grad, np.zeros((3, 3)), bounds)
        self.assertAlmostEqual(abs(value), abs(grad) @ bounds)

    def test_worst_case_against_perturbed_solution(self):
        p = case.system()
        q = case.solve(p, 3.65)
        g = case.peak(p, q)
        _, _, grad, hess = case.sensitivities(p, 3.65, q)
        delta, predicted = case.worst_case(grad, hess, case.BOUNDS)
        perturbed = case.system(delta)
        actual = case.peak(perturbed, case.solve(perturbed, 3.65, q)) - g
        self.assertLess(abs(predicted - actual) / g, 1e-4)
        self.assertLess(abs(predicted - actual), abs(grad @ delta - actual))
