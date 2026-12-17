"""Check the two directly computed stationary curves of GT2006-90147, Fig. 7."""

import unittest
from importlib import import_module

import numpy as np

from examples.peak_support import cubic_orbit, cubic_peak, peak_sensitivity

cubic = import_module("examples.2006_direct_resonance.cubic")


class CubicBackbone(unittest.TestCase):
    def test_phase_chart_against_one_harmonic_solution(self):
        p, w, q, _ = cubic_peak(0.1, harmonics=1)
        self.assertAlmostEqual(w, np.sqrt(40 + 0.75 * 0.1 * 31.25**2), places=10)
        for harmonic in (False, True):
            dw, slope, curvature = cubic.check_peak(p, 0.0, w, q, harmonic=harmonic)
            self.assertAlmostEqual(dw, -0.8 / w, places=11)
            self.assertLess(abs(slope), 1.0e-10)
            self.assertAlmostEqual(curvature / (-31.25 * (w / 0.8) ** 2), 1.0, places=10)

    def test_independent_stationary_points(self):
        p, old, row = cubic.peak_pair(0.1)
        self.assertGreater(row["harmonic_peak"], old["H1"])
        self.assertGreater(row["harmonic_omega"] - row["omega"], 3.0e-5)
        for prefix, harmonic in (("", None), ("harmonic_", 1)):
            w, q, _, _ = cubic_orbit(p, row[prefix + "angle"])
            # Independent fixed-frequency derivatives on a regular part of the branch.
            direct = peak_sensitivity(p, w, q, "k", harmonic=harmonic)
            self.assertLess(abs(direct["slope"]), 1.0e-7)
            np.testing.assert_allclose(direct["curvature"], row[prefix + "curvature"], rtol=1.0e-7)
            self.assertLess(row[prefix + "curvature"], 0.0)

    def test_stiff_end_and_sampling(self):
        grid = cubic.stiffness_grid()
        self.assertGreaterEqual(np.count_nonzero(grid <= 1.0), 100)
        self.assertTrue(np.all(np.diff(grid) > 0))
        self.assertTrue(set(cubic.SHOWN).issubset(grid))
        _, _, row = cubic.peak_pair(30.0)
        self.assertAlmostEqual(row["omega"], 149.239983, places=5)
        self.assertAlmostEqual(row["harmonic_peak"], 30.688037, places=5)
        for prefix in ("", "harmonic_"):
            self.assertLess(row[prefix + "residual"], 1.0e-8)
            self.assertLess(abs(row[prefix + "slope_phi"]), 1.0e-8)
            self.assertLess(row[prefix + "curvature"], 0.0)
            self.assertGreater(abs(row[prefix + "omega_phi"]), 1.0e-4)
