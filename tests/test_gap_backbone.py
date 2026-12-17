"""Regular signed peaks and grazing boundaries for GT2006-90147, Figs. 5–6."""

import unittest
from importlib import import_module

import numpy as np

gap = import_module("examples.2006_direct_resonance.gap")


def warm_start(law, g, values):
    seed = gap.linear_seed(gap.gap_problem(0, g, law))
    for k in values:
        problem = gap.gap_problem(k, g, law)
        omega, q, _, _ = gap.phase_section(problem, 0, seed)
        seed = np.r_[q.numpy().ravel(), omega]
    return seed


class GapBackboneTest(unittest.TestCase):
    def test_closed_and_open_limits(self):
        for law in gap.LAWS:
            for g, omega in [(-100, np.sqrt(140)), (100, np.sqrt(40))]:
                problem = gap.gap_problem(100, g, law)
                peak, _ = gap.section_peak(problem, gap.linear_seed(problem, g < 0))
                self.assertAlmostEqual(peak["max_x"], 62.5)
                self.assertAlmostEqual(peak["omega"], omega)
                self.assertEqual(peak["crossings"], 0)

    def test_grazing_is_not_a_regular_peak(self):
        problem = gap.gap_problem(100, 62.5, "continuous")
        with self.assertRaisesRegex(ValueError, "grazing"):
            gap.section_peak(problem, gap.linear_seed(problem))

    def test_zero_gap_has_identical_physical_laws(self):
        for law in gap.LAWS:
            seed = warm_start(law, 0, [20, 50])
            peak, _ = gap.section_peak(gap.gap_problem(100, 0, law), seed)
            self.assertAlmostEqual(peak["omega"], 8.24279551, places=6)
            self.assertAlmostEqual(peak["max_x"], 42.90292268, places=6)
            self.assertEqual(peak["crossings"], 2)
            self.assertLess(peak["right_slope"], 0)
            self.assertGreater(peak["left_slope"], 0)

    def test_stiff_printed_peak_has_two_lower_neighbors(self):
        values = [20, 50, 100, 200, 400, 600, 800, 1200, 1500, *range(1750, 10000, 250)]
        seed = warm_start("printed", 10, values)
        peak, _ = gap.section_peak(gap.gap_problem(10000, 10, "printed"), seed)
        self.assertAlmostEqual(peak["omega"], 11.57789051, places=6)
        self.assertAlmostEqual(peak["max_x"], 10.79847036, places=6)
        self.assertLess(peak["residual"], 1e-8)
        self.assertLess(abs(peak["slope"]), 1e-8)
        self.assertGreater(min(peak["left_drop"], peak["right_drop"]), 1e-6)
        self.assertGreater(abs(peak["omega_phi"]), 0.07)
