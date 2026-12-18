"""Independent checks of the synchronous 2D rub example."""

import unittest

from demo.rub_peaks import GAP, SEARCH, circular_peak, rotating_growth, rotor
from nhp.analysis.stability import StabilitySolver


class RubPeaks(unittest.TestCase):
    def test_same_peak_on_both_backends(self):
        for mu, guess in ((0.7, 200), (0.2, 216)):
            w, r = circular_peak(80, mu)
            growth = rotating_growth(w, r, mu)
            self.assertGreater(r, GAP)
            self.assertEqual(growth > 0, mu == 0.7)
            for method in ("analytic", "ad"):
                with self.subTest(mu=mu, method=method):
                    problem = rotor(80, mu, method)
                    # The upper branch can coexist with a free response at this speed.
                    start = SEARCH.solve(rotor(80, 0.7, method), 200)
                    if mu == 0.2:
                        start = SEARCH.solve(
                            rotor(80, 0.4, method), 207, coefficients=start.coefficients
                        )
                    peak = SEARCH.solve(problem, guess, coefficients=start.coefficients)
                    self.assertEqual(peak.kind, "stationary")
                    self.assertAlmostEqual(peak.frequency, w, places=6)
                    self.assertAlmostEqual(peak.amplitude, r, places=12)
                    self.assertGreater(r, max(peak.left.amplitude, peak.right.amplitude))
                    modes, _ = StabilitySolver(problem).solve(
                        problem.scalar(peak.frequency), peak.coefficients
                    )
                    self.assertAlmostEqual(modes[:, 0].max(), growth, places=6)

    def test_peak_stability_changes_at_fixed_unbalance(self):
        for mu, sign in ((0.375, -1), (0.376, 1)):
            growth = rotating_growth(*circular_peak(80, mu), mu)
            self.assertGreater(sign * growth, 0.0)
        with self.assertRaises(ValueError):
            rotating_growth(200, GAP, 0.7)
