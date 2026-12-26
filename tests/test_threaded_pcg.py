"""CPU PCG checks without a GPU, external matrices or optional libraries."""

import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags

from research.sparse_solvers.threaded import threaded


class ThreadedPCGTests(unittest.TestCase):
    def test_jacobi_rescaling_and_multiple_loads(self):
        a = diags([1e-6, 1.0, 1e6], format="csr")
        b = np.array([1.0, 2.0, 3.0])
        previous = torch.get_num_threads()
        with threaded(a, threads=2) as solve:
            self.assertEqual(torch.get_num_threads(), 2)
            x, steps = solve(b, 1e-10, 10)
            zero, no_steps = solve(0 * b, 1e-10, 10)
            y, _ = solve(-b, 1e-10, 10)
        self.assertEqual(torch.get_num_threads(), previous)
        self.assertEqual((steps, no_steps), (1, 0))
        np.testing.assert_array_equal(zero, 0)
        np.testing.assert_allclose(a @ x, [1, 2, 3])
        np.testing.assert_allclose(a @ y, [-1, -2, -3])

    def test_iteration_cap_keeps_the_approximation(self):
        a = csr_matrix([[4.0, 1.0], [1.0, 3.0]])
        b = np.array([1.0, 0.0])
        with threaded(a, threads=1) as solve:
            first, count = solve(b, 1e-12, 1)
            x, total = solve(b, 1e-12, 10)
        self.assertEqual((count, total), (1, 2))
        np.testing.assert_allclose(first, [0.25, 0])
        np.testing.assert_allclose(a @ x, b, atol=1e-12)
        np.testing.assert_array_equal(b, [1, 0])

    def test_breakdown_restores_threads(self):
        a = csr_matrix([[1.0, 2.0], [2.0, 1.0]])
        previous = torch.get_num_threads()
        with self.assertRaises(ArithmeticError), threaded(a, threads=2) as solve:
            solve(np.array([1.0, -1.0]), 1e-12, 2)
        self.assertEqual(torch.get_num_threads(), previous)
