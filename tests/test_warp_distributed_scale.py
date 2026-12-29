"""Small CPU verification of the coupled manufactured benchmark."""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from nhp.harmonic.jenkins import pairs
from research.cuda_fem.warp_distributed_scale import benchmark, certify, problem


class DistributedScaleTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
    def test_modes_replay_the_manufactured_orbit(self):
        result = benchmark(6, "cpu", repeat=1, compare=True)
        expected = {"cpu", "cpu_fast", "warp", "resident", "events", "tiled", "adaptive"}
        self.assertEqual(set(result["median_ms"]), expected)
        self.assertEqual(set(result["choices"]), {"forward"})
        warm, trial = result["trials"]
        self.assertEqual(warm["order"], list(reversed(trial["order"])))
        for k in expected:
            self.assertLess(trial[k]["residual_um"], 2e-10)
            self.assertEqual(trial[k]["open_points"], 2)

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
