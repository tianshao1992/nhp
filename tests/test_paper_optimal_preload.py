"""Analytic half-cycle checks for the constant-load resonance in GT2006-90147."""

from importlib import import_module
from unittest import TestCase

import numpy as np

problem = import_module("papers.2006_direct_resonance.optimal_preload")


class LocalPreloadTests(TestCase):
    def test_waveform_stationarity_and_replay(self):
        state, data = problem.peak()
        self.assertAlmostEqual(data["preload"], 445.987498, places=5)
        self.assertAlmostEqual(data["max_x"], 8.96660635, places=7)
        self.assertLess(data["closure"], 1e-9)
        self.assertLess(data["energy_error"], 1e-7)
        self.assertLess(problem.replay(state), 1e-7)
        self.assertTrue(data["interior_margin"] > 0)
        # Independent finite changes in the two different directions.
        w, p = state[-2:]
        for side in (-1, 1):
            shifted = problem.orbit(state, w + side * 0.002, p)
            self.assertLess(shifted[0], state[0])
            _, neighbor = problem.peak("wave", p + side * 2, seed=state)
            self.assertGreater(neighbor["max_x"], state[0])
        self.assertLess(data["frequency_curvature"], 0)
        self.assertGreater(data["envelope_curvature"], 0)
        np.testing.assert_allclose(
            problem.curvature(state, "wave", 0.0002),
            problem.curvature(state, "wave", 0.001),
            rtol=0.001,
            atol=1e-10,
        )

    def test_observable_and_harmonic_truncation_are_distinct(self):
        state, first = problem.peak("first")
        self.assertLess(problem.replay(state), 1e-7)
        self.assertAlmostEqual(first["preload"], 442.718986, places=5)
        self.assertGreater(first["envelope_curvature"], 0)
        self.assertLess(first["frequency_curvature"], 0)
        theory = problem.single_harmonic()
        self.assertAlmostEqual(theory["omega"] ** 2, 55)
        self.assertAlmostEqual(theory["preload"], 448.458785, places=5)
        self.assertGreater(theory["preload"] - first["preload"], 5.0)
        self.assertLess(theory["preload"], problem.PAPER)

    def test_discard_invalid_or_unresolved_orbits(self):
        state, _ = problem.peak()
        invalid = state.copy()
        invalid[-1] = 10000
        with self.assertRaisesRegex(ValueError, "partially sliding"):
            problem.check(invalid)
        invalid = state.copy()
        invalid[2] += 0.01
        with self.assertRaisesRegex(RuntimeError, "closure"):
            problem.check(invalid)
        with self.assertRaisesRegex(RuntimeError, "resolution"):
            problem.check(state, panels=2)
        with self.assertRaises(ValueError):
            problem.peak(preload=0.0)
        with self.assertRaises(ValueError):
            problem.peak("unknown")
