"""Independent return map on a coupled 8-DOF chain with short slip intervals."""

import unittest

import numpy as np

from research.sparse_solvers.contact_branch import CASES, OMEGA, trace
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
