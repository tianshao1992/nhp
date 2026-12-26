"""Exact H1 friction and separation, then an unreduced chain with fixed external loading."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nhp.fem import ContactHarmonics
from research.sparse_solvers.contact_precision import _ramp, manufactured, study


class ContactPrecisionTests(unittest.TestCase):
    def test_log_steps_preserve_failed_attempts_budget_and_direction(self):
        def attempt(k, seed, polish):
            passed = seed is None or 0.25 <= k / seed <= 4
            return {"passed": passed}, SimpleNamespace(displacement=k) if passed else None

        rows = list(_ramp([1, 16, 1], attempt, substeps=2))
        self.assertEqual([r["k"] for r in rows], [1, 16, 4, 16, 1, 4, 1])
        self.assertEqual([r["seed_k"] for r in rows], [None, 1, 1, 4, 16, 16, 4])
        short = list(_ramp([1, 16], attempt, substeps=1))
        self.assertTrue(short[-1]["passed"])
        self.assertNotEqual(short[-1]["k"], short[-1]["target"])

    def test_open_sliding_orbit_with_common_motion(self):
        for backend in ("analytic", "ad"):
            rows = list(manufactured([10.0, 2.0**54], [0.0, 1.5], backend))
            self.assertEqual([r["factorizations"] for r in rows], [2, 0, 0, 0])
            for r in rows:
                self.assertTrue(r["passed"], r)
                self.assertLess(r["exact_error"], 1e-9)
            self.assertTrue(rows[0]["field_passed"])
            self.assertFalse(rows[-1]["field_passed"])
            self.assertGreater(rows[-1]["reaction_gap"], 0.1)

    def test_stiffness_sweep_reuses_frequencies_but_never_seeds_from_failure(self):
        original = ContactHarmonics.solve

        def fail_at_middle(solver, omega, b, law, config, **kwargs):
            if law.ky == 100:
                raise ArithmeticError("controlled rejection")
            return original(solver, omega, b, law, config, **kwargs)

        with patch.object(ContactHarmonics, "solve", fail_at_middle):
            rows = list(study([10, 100, 1000], [1.4], [0.15], compare_starts=True))
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r["factorizations"] for r in rows), 4)
        self.assertEqual([r["seed_k"] for r in rows[-3:]], [10, 10, None])
        self.assertTrue(all(not r["passed"] and r["field_passed"] is None for r in rows[2:5]))
        self.assertLess(rows[-1]["start_difference"], 1e-8)
