import importlib
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nhp import ArcLengthSolver, NewtonSolver, SolverError
from nhp.analysis.sensitivity import SensitivitySolver
from nhp.analysis.stability import StabilitySolver
from nhp.timing import Timings, measure


class TimingTests(unittest.TestCase):
    def test_totals_include_nested_stages_and_failed_calls(self):
        timings = Timings()
        with patch("nhp.timing.perf_counter", side_effect=[1.0, 2.0, 4.0, 7.0, 8.0, 9.0]):
            with measure(timings, "outer"):
                with measure(timings, "inner"):
                    pass
            with self.assertRaisesRegex(RuntimeError, "failed"):
                with measure(timings, "inner"):
                    raise RuntimeError("failed")
        self.assertEqual(timings.summary(), {"outer": (1, 6.0, 6.0), "inner": (2, 3.0, 2.0)})

    def test_timing_leaves_numerical_results_unchanged(self):
        demo = importlib.import_module("demo.1_gap_1d_r")

        def solve(hook):
            problem = demo.make_problem(timing_hook=hook)
            newton = NewtonSolver(problem, max_iter=24)
            arc = ArcLengthSolver(problem, arc_len=0.01, max_iter=24)
            w, q = newton.solve_w_p_X(6.3, 1.0, "k")
            w_next, q_next = arc.solve_w_X(w, q)
            sensitivity = SensitivitySolver(problem).solve1(w_next, q_next, "w")
            exponents, _ = StabilitySolver(problem).solve(w_next, q_next)
            return newton.last_info, arc.last_info, w_next, q_next, sensitivity, exponents

        with patch("nhp.timing.perf_counter", side_effect=AssertionError("timing is disabled")):
            baseline = solve(None)
        timings = Timings()
        profiled = solve(timings)
        self.assertEqual(baseline[:2], profiled[:2])
        for expected, actual in zip(baseline[2:], profiled[2:]):
            np.testing.assert_array_equal(expected, actual)
        counts = timings.summary()
        for stage in (
            "solver.peak",
            "solver.arclength",
            "sensitivity.first",
            "stability.hill",
            "stability.eigenproblem",
        ):
            self.assertEqual(counts[stage][0], 1, stage)
        for stage in (
            "solver.newton",
            "solver.equilibrium",
            "solver.linear_solve",
            "aft.project_force",
        ):
            self.assertGreater(counts[stage][0], 0, stage)

    def test_rejected_newton_correction_is_recorded(self):
        demo = importlib.import_module("demo.1_gap_1d_r")
        timings = Timings()
        problem = demo.make_problem(timing_hook=timings)
        newton = NewtonSolver(problem, max_iter=0)
        with self.assertRaises(SolverError):
            newton.solve_w_X(6.3, X0=torch.zeros(8, dtype=torch.float64))
        self.assertEqual(timings.summary()["solver.newton"][0], 1)
        self.assertFalse(newton.last_info.converged)


if __name__ == "__main__":
    unittest.main()
