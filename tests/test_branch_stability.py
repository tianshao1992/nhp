"""Fold, sensitivity and independent time-domain checks for the two-mass spring."""

import unittest

import numpy as np

from demo.branch_stability import checks, fold, oscillator, trace
from nhp.analysis.stability import StabilitySolver


class BranchStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A coarse sweep is enough to seed the exact corrections used in both checks.
        cls.branch = trace(0.175, arc_len=0.045)

    def test_three_solutions_and_independent_checks(self):
        rows = checks(self.branch)
        self.assertEqual([r["hill"] > 0 for r in rows], [False, True, False])
        np.testing.assert_allclose(
            [r["amplitude"] for r in rows], [0.9535533, 0.8574079, 0.1571430], atol=1e-6
        )
        for row in rows:
            self.assertAlmostEqual(row["hill"], row["floquet"], delta=1e-6)
            self.assertLess(row["closure"], 1e-6)
            self.assertAlmostEqual(row["dA_dk"], row["finite_difference"], delta=1e-7)

    def test_folds_have_neutral_modes_and_no_interpolated_derivatives(self):
        p = oscillator(0.175)
        w, q, _, slope, changes = self.branch
        np.testing.assert_array_equal(
            np.flatnonzero(np.isnan(slope)), np.sort(np.r_[changes, changes + 1])
        )
        for i, expected in zip(changes, [2.33771212, 2.08317792], strict=True):
            omega, x = fold(p, w[i], q[i])
            self.assertAlmostEqual(omega, expected, places=6)
            exponents, _ = StabilitySolver(p).solve(p.scalar(omega), p.coefficients(x))
            self.assertLess(abs(exponents[:, 0].max()), 1e-7)
