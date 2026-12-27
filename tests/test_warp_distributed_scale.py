"""Small CPU verification of the coupled manufactured benchmark."""

import unittest
from dataclasses import replace

import numpy as np

from nhp.harmonic.jenkins import pairs
from research.cuda_fem.warp_distributed_scale import certify, problem


class DistributedScaleTests(unittest.TestCase):
    def test_independent_solution_and_wrong_branch_rejection(self):
        eq, q, start = problem(6)
        self.assertTrue(np.all(eq.g[1, :3, 3:6].imag != 0))
        self.assertLess(np.max(abs(eq.residual(q))), 1e-12)
        self.assertGreater(np.max(abs(eq.residual(pairs(start.reshape(eq.free.shape))))), 1e-4)
        expected = eq.orbit(q)
        answer = eq.newton(initial=start)
        row = certify(eq, q, expected, answer)
        self.assertEqual((row["open_points"], row["slip_points"]), (2, 4))
        self.assertLess(row["displacement_relative"], 1e-9)
        with self.assertRaises(AssertionError):
            certify(eq, q, expected, replace(answer, slipped=~answer.slipped))
        with self.assertRaises(ArithmeticError):
            certify(eq, q, expected, replace(answer, displacement=start))
