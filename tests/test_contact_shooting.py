"""Independent return map on a coupled 8-DOF chain with short slip intervals."""

import unittest

import numpy as np

from research.sparse_solvers.contact_branch import CASES, OMEGA, trace
from research.sparse_solvers.contact_duration import crossings, follow, grazing
from research.sparse_solvers.contact_shooting import SIZE, _Cycle, _seed, diagnose


class ShootingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = CASES[31]
        _, cls.roots = trace(cls.case)

    def test_match_jacobian_includes_event_times_and_reset(self):
        out = self.roots[0]
        law = self.case.law(self.case.target)
        start, modes, seed = _seed(law, OMEGA, out.x, out.displacement)
        cycle = _Cycle(law, OMEGA, start, modes)
        _, jac = cycle.match(seed)
        direction = np.sin(np.arange(len(seed)))
        ds = 1e-7
        r1, _ = cycle.match(seed + ds * direction)
        r0, _ = cycle.match(seed - ds * direction)
        np.testing.assert_allclose((r1 - r0) / (2 * ds), jac @ direction, rtol=2e-6, atol=2e-7)
        self.assertEqual(cycle.n, SIZE * len(modes))

    def test_two_orbits_at_nearby_stiffness_against_perturbed_flows(self):
        for impacts, out in zip((5, 4), self.roots, strict=True):
            row = diagnose(self.case, out.x, out.displacement, 560, difference=True)
            self.assertTrue(row["passed"], row)
            self.assertEqual(row["impacts"], impacts)
            self.assertLess(row["guard"], 1e-8)
            self.assertLess(row["closure"], 1e-9)
            self.assertLess(row["fd_fine"], 1e-5)
            self.assertAlmostEqual(row["radius"], row["fd_radius"], delta=1e-5)
            self.assertEqual(row["growth"] > 0, impacts == 5)

    def test_closed_but_invalid_four_contact_orbit_must_have_no_growth(self):
        out = self.roots[1]
        row = diagnose(self.case, out.x, out.displacement, self.case.target, samples=64)
        self.assertFalse(row["passed"])
        self.assertLess(row["closure"], 1e-9)
        self.assertIn("Invalid open", row["error"])
        self.assertGreater(row["gap_peak"], 0.1)
        self.assertAlmostEqual(row["gap_phase"], 4.35, delta=0.01)
        self.assertIsNone(row["growth"])
        self.assertIsNone(row["radius"])

    def test_grazing_is_distinct_from_the_five_contact_turn(self):
        before, limit, after = grazing(self.roots[1], 128)
        self.assertTrue(before["passed"])
        self.assertFalse(after["passed"])
        self.assertIsNone(limit["radius"])
        self.assertLess(abs(limit["gap_peak"]), 1e-8)
        widths = np.array([43, 38, 33, 28, 24, 22, 20, 18, 16, 14, 13, 12, 11, 10, 9, 8]) / 1000
        path = list(follow(self.roots[0], widths, samples=128))
        rejected = [r for r, _, _ in path if not r["passed"]]
        self.assertEqual(len(rejected), 1)
        self.assertLess(rejected[0]["stick"], 0)
        self.assertIsNone(rejected[0]["radius"])
        self.assertLess(limit["k"], 562.6)
        self.assertGreater(max(r["k"] for r, _, _ in path if r["passed"]), 562.6)
        a, b = [r for r, _, _ in crossings(path, 562.6, samples=128, difference=True)]
        for row in (a, b):
            self.assertTrue(row["passed"], row)
            self.assertEqual(row["impacts"], 5)
            self.assertLess(row["fd_fine"], row["fd_coarse"])
        self.assertGreater(a["stick"], 0)
        self.assertEqual(b["stick"], 0)
        self.assertGreater(a["radius"], 1)
        self.assertLess(b["radius"], 1)

    def test_duration_requires_descending_grid_and_the_five_contact_seed(self):
        with self.assertRaisesRegex(ValueError, "decreasing"):
            list(follow(self.roots[0], [0.03, 0.04]))
        with self.assertRaisesRegex(ValueError, "five contacts"):
            list(follow(self.roots[1], [0.03]))
