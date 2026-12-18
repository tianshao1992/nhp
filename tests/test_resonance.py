"""Regression checks for peak continuation, correction and minimization."""

import unittest
from importlib import import_module

import torch

from nhp.analysis.resonance import check_maximum, decade_peaks, minimum_peak
from nhp.local import NewtonSolver
from nhp.models.peaks import preload_peaks, stiffness_peaks


class ResonanceTests(unittest.TestCase):
    def test_gap_corrects_decade_and_nondecade_endpoint_with_both_backends(self):
        demo = import_module("demo.1_gap_1d_r")
        results = []
        for backend in ("ad", "analytic"):
            problem = demo.make_problem(backend)
            newton = NewtonSolver(problem, max_iter=24, max_err=1e-10)
            points = stiffness_peaks(problem, newton, stop=10.1)
            points, cases = decade_peaks(points, newton, "k")
            self.assertEqual([point.parameter for point in cases], [1.0, 10.0])
            self.assertEqual(points[-1].parameter, 10.1)
            self.assertTrue(all(point.info.converged for point in points))
            self.assertLess(check_maximum(newton, "k", cases[-1]), 0)
            results.append(cases[-1])

        self.assertAlmostEqual(results[0].frequency.item(), 6.55942466, places=7)
        torch.testing.assert_close(results[0].coefficients, results[1].coefficients)

    def test_preload_refines_a_minimum_and_verifies_both_frequency_neighbors(self):
        demo = import_module("demo.1_friction_1d_r")
        problem = demo.make_problem(2, derivatives="analytic")
        newton = NewtonSolver(problem, max_iter=30, max_err=1e-9)
        points = preload_peaks(problem, newton, stop=420, seeds=(395, 410))
        best, refined = minimum_peak(points, newton, "n0")
        self.assertTrue(refined)
        self.assertAlmostEqual(best.parameter, 410.16994, delta=1e-4)
        self.assertLess(best.amplitude, min(point.amplitude for point in points))
        self.assertLess(check_maximum(newton, "n0", best, dw=0.005), 0)
        _, cases = decade_peaks(points, newton, "n0", optimum=best, include_end=True)
        self.assertEqual([point.parameter for point in cases], [395, best.parameter, 420])

    def test_preload_boundary_is_a_sample_not_a_refined_minimum(self):
        demo = import_module("demo.1_friction_1d_r")
        problem = demo.make_problem(2, derivatives="analytic")
        newton = NewtonSolver(problem, max_iter=30, max_err=1e-9)
        points = preload_peaks(problem, newton, stop=20)
        best, refined = minimum_peak(points, newton, "n0")
        self.assertFalse(refined)
        self.assertIs(best, points[-1])
