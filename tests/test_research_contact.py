"""Petrov 2003 extension. No cached result files are needed."""

import unittest
from math import tau

import numpy as np

from research.contact_branches.normal import discover
from research.contact_branches.run import compare


class ContactBranchTests(unittest.TestCase):
    def test_normal_event_search(self):
        # 两折点外一支，折点间三支。The lower orbit starts lifting off near 10.36.
        for omega, count, closed in [(10.2, 1, True), (10.36, 3, False), (10.5, 1, False)]:
            with self.subTest(omega=omega):
                _, _, seeds = discover(omega, cells=240)
                self.assertEqual(len(seeds), count)
                self.assertEqual(seeds[0].angle == tau, closed)
        with self.assertRaises(ValueError):
            discover(10.3, n0=0)

    def test_section_without_continuation_seeds(self):
        rows, branch, _, _ = compare()
        self.assertIsNone(branch.failure)
        self.assertEqual([r["crossing"] for r in rows], [1, 2, 3])
        np.testing.assert_allclose(
            [r["angle"] for r in rows], [tau, 4.012510212, 3.580818974], atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            [r["growth"] for r in rows], [-0.2, 0.094061, -0.136454], atol=1e-6
        )
        for r in rows:
            with self.subTest(crossing=r["crossing"]):
                self.assertLess(r["residual_inf"], 1e-9)
                self.assertLess(r["crossing_error"], 1e-8)
                self.assertLess(abs(r["open_fraction"] - r["open_shooting"]), 2e-5)
                self.assertLess(abs(r["sigma_y"] - r["sigma_y_shooting"]), 2e-4)
                self.assertLess(r["ad_q_error"], 1e-9)
                self.assertLess(r["ad_dAy_error"], 1e-9)
                self.assertLess(r["ad_dsigma_error"], 1e-9)
                self.assertLess(abs(r["dAy_dky"] - r["dAy_dky_fd"]), 1e-6)
                self.assertLess(abs(r["dsigma_y_dky"] - r["dsigma_y_dky_fd"]), 1e-7)
