"""Physical cross-checks that are independent of the dense or matrix-free tangent."""

import unittest
from unittest.mock import patch

import numpy as np

from demo.stop_balance import Oscillator, cold_start, compare, project, static_case


class StopBalanceTests(unittest.TestCase):
    def test_one_and_two_sided_clipped_cosine(self):
        # Positive cos(theta) - 1/2 on the arc (-pi/3, pi/3).
        a = np.pi / 3
        mean = (np.sin(a) - a / 2) / np.pi
        first = (a - np.sin(a) * np.cos(a)) / np.pi
        for pair in (False, True):
            for phi in (0.0, 0.53, -0.31):
                phase = np.exp(1j * phi)
                f, duty, ratio = project(Oscillator(pair, gap=0.5, stop=1), [0, phase])
                np.testing.assert_allclose(
                    f, [0 if pair else mean, (1 + pair) * first * phase], atol=2e-13, rtol=0
                )
                self.assertAlmostEqual(duty, (1 + pair) / 3)
                self.assertTrue(0 < ratio < 1)

    def test_empty_contact_and_nonphysical_input(self):
        model = Oscillator(True)
        f, duty, ratio = project(model, [0, 0.2])
        self.assertFalse(f.any())
        self.assertEqual((duty, ratio), (0, 0))
        for q in ([1j, 1], [0, np.nan], [[0], [1]], [1]):
            with self.assertRaises(ValueError):
                project(model, q)

    def test_solver_agreement_does_not_certify_the_omitted_band(self):
        for pair in (False, True):
            low, higher = compare(Oscillator(pair), (1, 3))
            for row in (low, higher):
                self.assertLess(row.motion_difference_m, 1e-9)
                self.assertLess(row.reaction_difference_N, 1e-8)
                self.assertLess(row.equilibrium_N, 1e-8)
                self.assertLess(row.force_defect_N, 1e-8)
                self.assertLess(row.quadrature_change_N, 1e-9)
            self.assertGreater(low.tail_ratio, 0.65)
            self.assertLess(higher.tail_ratio, low.tail_ratio)
            self.assertGreater(higher.peak_N, low.peak_N)
            self.assertLess(higher.return_m_s, low.return_m_s)

    def test_stiff_static_reassembly(self):
        info = static_case()
        self.assertLess(info["motion_before_m"], 1e-9)
        self.assertGreater(info["force_before_N"], 1e-5)
        self.assertLess(info["force_after_N"], 1e-8)
        self.assertLess(info["motion_after_m"], 1e-9)

    def test_cold_failure_is_not_a_zero_amplitude(self):
        with patch("demo.stop_balance.solve_receptance", side_effect=ArithmeticError("test")):
            trials = list(cold_start(Oscillator(False), 7))
        self.assertEqual([x["method"] for x in trials], ["direct", "gmres"])
        for row in trials:
            self.assertIn("ArithmeticError", row["status"])
            self.assertIsNone(row["fundamental_m"])
